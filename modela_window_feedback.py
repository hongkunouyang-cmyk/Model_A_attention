"""双窗口中对原生权重求共享的带阻尼校正，包含前一预测场的传播导数。"""
import math
import torch

def gate_value(x):
    return .5*torch.erf(x/math.sqrt(2))+x*torch.exp(-.5*x.square())/math.sqrt(2*math.pi)

@torch.no_grad()
def wire_feedback(problem,modes,sref,scales):
    model=problem.model;firstslot=22+8*modes
    slots=slice(firstslot,firstslot+32)
    out=model.preprocess.layers[-1]
    out.weight[slots].zero_();out.bias[slots].zero_()
    for block in model.blocks:
        for l in (block.Attn.out_linear,block.ln_mlp1[1].layers[-1]):
            l.weight[slots].zero_();l.bias[slots].zero_()
        for l in (block.Attn.in_project_x,block.Attn.in_project_fx,block.ln_mlp1[1].layers[0]):
            l.weight[:,slots].zero_()
    block=model.blocks[-1];ln=block.ln_mlp1[0]
    first,last=block.ln_mlp1[1].layers[0],block.ln_mlp1[1].layers[-1]
    ln.bias[slots].zero_()
    epsilon=.012
    for j in range(4):
        for c in range(4):
            feat=4*j+c
            for p,(amp,shift,coef) in enumerate(((epsilon,1.,.5/epsilon),(-epsilon,1.,-.5/epsilon),(1.,0.,-.5),(-1.,0.,.5))):
                idx=8*modes+4*feat+p
                w=first.weight.new_zeros(first.in_features,dtype=torch.float64)
                w[firstslot+feat]=amp
                w[6+j]=shift/(.1*scales[j])
                w[0]=-w.sum()
                first.weight[idx].copy_(w*sref/ln.weight.double());first.bias[idx]=-(first.weight[idx].double()@ln.bias.double())
                last.weight[11:15,idx].zero_();last.weight[15:19,idx].zero_()
                last.weight[11+c,idx]=.003*coef;last.weight[15+c,idx]=-.003*coef

def add_spatial_feedback(problem,raw,modes,count,fraction=1.):
    for b,change in zip(problem.model.blocks[:-1],raw.split(count),strict=True):
        m=b.ln_mlp1[1].layers[-1]
        time=change[:,:modes].flatten(1).T*fraction
        m.weight[22:22+4*modes,:count].add_(time);m.weight[22+4*modes:22+8*modes,:count].sub_(time)
        if change.shape[1]>modes:
            local=change[:,modes:].flatten(1).T*fraction
            start=22+8*modes
            m.weight[start:start+16,:count].add_(local);m.weight[start+16:start+32,:count].sub_(local)

class BatchedWindowLoss:
    def __init__(self,problem,records,assessment,gate):
        self.problem,self.records=problem,records
        self.fields=torch.cat([r.field for r in records])
        self.previous=torch.cat([r.context.previous for r in records])
        self.data_residual=torch.stack([(r.field[0].double()-r.target[0].double())/problem.scale.double() for r in records])
        self.shares=torch.stack([torch.full_like(problem.scale,.25) if r.data_weights is None else r.data_weights for r in records])
        self.bad=torch.stack([bad for bad,_ in assessment.active_sets]).double()
        self.active=[i for i,r in enumerate(records) if r.joint]
        if not self.active:
            return
        self.forces=torch.cat([records[i].context.forcing for i in self.active])
        self.ctx=records[self.active[0]].context
        self.bad_names=[set(assessment.active_sets[i][1]) for i in self.active]
        interface=problem.interface
        residuals,energies=[],[]
        for i in self.active:
            r=records[i]
            current=r.field[0,interface.nodes].double()-interface.reference_nodes(r.index)[interface.fit_mask]
            prev=r.context.previous[0,interface.nodes,:3].double()-interface.reference_nodes(r.index-1)[interface.fit_mask,:,:3]
            residuals.append(interface.vector(torch.cat((current[...,:3]-prev,current[...,3:4]),-1)))
            energies.append(interface.reference_energy(r.index))
        self.jres=torch.stack(residuals)
        self.energy=torch.stack(energies)

    def __call__(self,deltas,predecessors,homogeneous):
        from dataclasses import replace
        problem=self.problem
        current=torch.stack(deltas)
        gap=current if homogeneous else current+self.data_residual
        mse=gap.square().mean(1)
        loss=(mse*(self.shares+4*self.bad)).sum()
        if not self.active:
            return loss/len(self.records)
        physical=(current[self.active]*problem.scale.double()).to(self.fields)
        history=(torch.stack(predecessors)[self.active]*problem.scale.double()).to(self.previous)
        source=torch.zeros_like(self.forces) if homogeneous else self.forces
        interface=problem.interface
        j=-(interface.mass_dt[None,:,:,None]*(physical[:,interface.nodes,:3].double()-history[:,interface.nodes,:3].double())).sum(2)
        j=j-(interface.gradient[None]*physical[:,interface.nodes,3:4].double()).sum(2)
        if not homogeneous:
            j=j+self.jres
            physical=physical+self.fields[self.active]
            history=history+self.previous[self.active]
        loss=loss+interface.coefficient*(j.square().mean((1,2))/self.energy).sum()
        ctx=replace(self.ctx,previous=history,forcing=source)
        rule=problem.physics
        eq=rule.charge_equation_mse(physical,ctx,per_sample=True)
        eq.update(rule.control_equation_mse(physical,ctx,per_sample=True))
        bounds=rule.group_mse(physical,per_sample=True)
        for terms in (eq,bounds):
            for name,values in terms.items():
                weight=values.new_tensor([1./len(terms)+4.*(name in bad) for bad in self.bad_names])
                loss=loss+(values*weight).sum()
        return loss/len(self.records)
@torch.no_grad()
def feedback_update(problem,geometry,positions,psi,maps,scales,count,active,gate,controls,*,basis_cache=None,use_local=True):
    from modela_constrained_readout import SharedHeadCorrection
    if basis_cache is None:
        u,s,v=torch.linalg.svd(geometry,full_matrices=False,driver="gesvd")
        keep=s>s[0]*1e-6
        u,s,v=u[:,keep],s[keep],v[keep]
        transform=v.T*(math.sqrt(len(u))/s)
        basis=u*math.sqrt(len(u))
    else:
        basis,transform=basis_cache
    measured, traces, _ = problem.evaluate(active)
    records = problem.field_records(active,traces)
    original=SharedHeadCorrection(records,problem.physics,problem.interface,problem.scale,gate,([],transform))
    def assess(rows):
        # 同一条真实轨迹已记录各物理组的违约量，直接复用即可。
        parts = problem.objective_components(rows,active).sum().item()
        excess = sum(rows[key][9].item() for key in active)
        good = len(active)==len(rows) and excess==0.
        return parts+excess/len(rows), good, excess, parts
    objective=BatchedWindowLoss(problem,records,original,gate)
    mix=torch.eye(4,dtype=psi.dtype,device=psi.device)+torch.einsum("tl,lij->tij",psi,maps)
    if use_local:
        previous=torch.stack([r.context.previous[0].double()/problem.scale.double() for r in records])
        x=previous/scales
        multipliers=gate_value(x)
        old_local=torch.cat([b.ln_mlp1[1].layers[-1].weight[22+8*len(maps):22+8*len(maps)+16,:count].detach().double().T for b in problem.model.blocks[:-1]],0)
        local_amplitudes=(geometry@old_local).reshape(len(geometry),4,4)
        derivative=(2.-x.square())*torch.exp(-.5*x.square())/(math.sqrt(2*math.pi)*scales)
    feature_count=len(maps)+(4 if use_local else 0)
    gram=transform.new_zeros((feature_count,feature_count))
    for t,row in enumerate(records):
        local=psi[t].expand(len(basis),-1)
        if use_local:
            local=torch.cat((local,multipliers[t]),1)
        cumulative=local if row.previous_slot is None else cumulative+local
        gram.add_(cumulative.T@cumulative,alpha=1./(len(basis)*len(records)))
    eig,axes=torch.linalg.eigh(gram)
    whitener=(axes*eig.clamp_min(eig[-1]*1e-8).rsqrt())@axes.T
    # 位置和历史通道共用同一套空间系数，反向使用本窗口自由传播的切线。
    def gradient(z,homogeneous):
        with torch.enable_grad():
            z=z.detach().requires_grad_(True)
            coeff=torch.einsum("ij,rjc->ric",whitener,z)
            planes=(basis@coeff.flatten(1)).reshape(len(basis),feature_count,4)
            fixed=planes[:,:len(maps)].flatten(1)
            local=planes[:,len(maps):]
            deltas=[];predecessors=[]
            for t,row in enumerate(records):
                start,n=positions[t]
                pred_delta=(fixed.reshape(len(basis),len(maps),4)*psi[t,:,None]).sum(1)
                dp=torch.zeros_like(pred_delta) if row.previous_slot is None else deltas[row.previous_slot]
                pred_delta=pred_delta+dp@mix[t]
                if use_local:
                    pred_delta=pred_delta+(local*multipliers[t,:,:,None]).sum(1)
                    pred_delta=pred_delta+(local_amplitudes*(dp*derivative[t])[:,:,None]).sum(1)
                deltas.append(pred_delta)
                predecessors.append(dp)
            total=objective(deltas,predecessors,homogeneous)
            return torch.autograd.grad(total,z)[0].detach()
    z=transform.new_zeros((basis.shape[1],feature_count,4))
    residual=-gradient(z,False);d=residual.clone()
    energy=residual.square().sum();initial=energy.sqrt().item()
    if not math.isfinite(initial) or not initial:return None
    for i in range(160):
        hd=gradient(d,True)+controls["damping"]*d
        curvature=(d*hd).sum().item()
        if not math.isfinite(curvature) or curvature<=0:break
        alpha=energy.item()/curvature
        z.add_(d,alpha=alpha);residual.add_(hd,alpha=-alpha)
        new=residual.square().sum()
        if new.sqrt().item()<=initial*1e-4:break
        d=residual+(new/energy)*d;energy=new
    coeff=torch.einsum("ij,rjc->ric",whitener,z)
    raw=(transform@coeff.flatten(1)).reshape(len(transform),feature_count,4)
    saved=[b.ln_mlp1[1].layers[-1].weight.detach().clone() for b in problem.model.blocks[:-1]]
    old,passed,old_excess,old_parts = assess(measured)
    fraction=controls["relax"]
    best=math.inf
    while fraction>=torch.finfo(torch.float32).eps:
        for b,w in zip(problem.model.blocks[:-1],saved,strict=True):b.ln_mlp1[1].layers[-1].weight.copy_(w)
        add_spatial_feedback(problem,raw,len(maps),count,fraction)
        val,good,excess,parts = assess(problem.evaluate(active)[0])
        best=min(best,parts)
        if math.isfinite(val) and val<old and parts<old_parts and (not passed or good) and (not old_excess or excess<old_excess):
            print(f"Shared recurrent correction local={use_local} rank={transform.shape[1]} CG={i+1} fraction={fraction:.4g} objective={old_parts:.7g}->{parts:.7g}",flush=True)
            return dict(fraction=fraction,merit=val,excess=excess,rank=transform.shape[1],change=math.sqrt(2.)*fraction*raw.norm().item())
        fraction*=.5
    for b,w in zip(problem.model.blocks[:-1],saved,strict=True):b.ln_mlp1[1].layers[-1].weight.copy_(w)
    print(f"Shared recurrent direction rejected local={use_local} rank={transform.shape[1]} CG={i+1} objective={old_parts:.7g} best={best:.7g}",flush=True)
    return None

@torch.no_grad()
def refine_conditioned_pair(problem,optimizer,active,gate,controls,*,working_spec=None):
    from modela_recurrent_calibration import time_functions,protect_conditional
    from modela_mesh_features import _capture
    from modela_physics import StepContext
    from modela_train import _predict
    model=problem.model
    spec=working_spec if working_spec is not None else getattr(model,"modela_conditional_readout",None)
    if not spec or not active:
        return None
    count,modes=spec["size"],spec["modes"]
    first_time="feedback_scales" not in spec
    snapshot={key:p.detach().cpu().clone() for key,p in model.state_dict().items()} if first_time else None
    incoming=problem.objective_components(problem.evaluate(active)[0],active).sum().item() if first_time else None
    success=False
    try:
        if first_time:
            previous=torch.cat([r.context.previous[0].double()/problem.scale.double() for r in problem.field_records(active)])
            scales=previous.square().mean(0).sqrt().clamp_min(1e-5)
        else:
            scales=spec["feedback_scales"].to(problem.scale.device)
        positions=[(a,n) for a,b in problem.windows for n in range(a,b+1)]
        cache=getattr(problem,"conditional_spatial_basis",None)
        if cache is None or cache[0] is not spec:
            a,n=positions[0]
            frame=problem.frames[n]
            ctx=StepContext(n,problem.seeds[a-1],frame.forcing,problem.data.coordinates,
                            dt=frame.dt,previous_forcing=problem.forcings[a])
            predict=lambda:_predict(model,ctx,problem.data.normalization,None,problem.physics.project)
            _,hidden=_capture(predict,[b.ln_mlp1[1].layers[-1] for b in model.blocks[:-1]])
            geometry=torch.cat([h[:,:count] for h in hidden],1)
            del hidden
            u,s,v=torch.linalg.svd(geometry,full_matrices=False,driver="gesvd")
            keep=s>s[0]*1e-6
            basis=u[:,keep]*math.sqrt(len(u))
            transform=v[keep].T*(math.sqrt(len(u))/s[keep])
            cache=spec,geometry,(basis,transform)
            problem.conditional_spatial_basis=cache
        _,geometry,coordinates=cache
        if working_spec is None and "feedback_scales" not in spec and len(active)==len(positions):
            fields = problem.field_records(active)
            gaps = torch.stack([(row.field[0].double()-row.target[0].double())/problem.scale.double()
                                for row in fields])
            orthogonal = coordinates[0] / math.sqrt(len(geometry))
            remainder = gaps - orthogonal @ (orthogonal.T @ gaps)
            worst_floor = remainder.square().mean(1).sqrt().max().item()
            problem.limited_spatial_spec = spec if worst_floor > gate.data_rmse else None
            if problem.limited_spatial_spec is not None and getattr(problem,"reported_space_floor",None) is not spec:
                print(f"Measured spatial tangent floor {worst_floor:.7g} above original field criterion {gate.data_rmse:.7g}",flush=True)
                problem.reported_space_floor=spec
        observations=[]
        hook=model.blocks[0].ln_mlp1[0].register_forward_pre_hook(
            lambda _,args:observations.append(args[0][0,:,21].double().mean()/.1))
        try:
            problem.evaluate(active)
        finally:
            hook.remove()
        psi=time_functions(torch.stack(observations))
        maps=spec["history_coefficients"].to(problem.scale.device)
        if first_time:
            # 先在正在使用的时间响应系数上求完整双窗联合步，零步严格保持原网络。
            result=feedback_update(problem,geometry,positions,psi,maps,scales,count,active,gate,controls,
                                   basis_cache=coordinates,use_local=False)
            if result is not None:
                if working_spec is None:
                    optimizer.state.clear()
                success=True
                return result
            wire_feedback(problem,modes,spec["scale"],scales)
        result=feedback_update(problem,geometry,positions,psi,maps,scales,count,active,gate,controls,
                               basis_cache=coordinates)
        if result is None:
            return None
        if first_time:
            if problem.objective_components(problem.evaluate(active)[0],active).sum().item()>=incoming:
                return None
            spec["feedback_scales"]=scales.detach().cpu()
            if working_spec is None:
                protect_conditional(model,optimizer,count,modes)
        if working_spec is None:
            optimizer.state.clear()
        success=True
        return result
    finally:
        if first_time and not success:
            model.load_state_dict(snapshot)

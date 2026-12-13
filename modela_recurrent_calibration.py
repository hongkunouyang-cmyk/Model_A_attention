"""在同一 Transolver 的原生权重中拟合两个自由窗口共享的几何特征和激励响应。"""
import math
import torch
from modela_joint_readout import set_linear_precision
from modela_train import _predict, drive_change, StepNotAccepted
from modela_physics import StepContext
from modela_adaptive_mesh import _choose_features
from modela_mesh_features import _capture

@torch.no_grad()
def prepare_carriers(problem):
    model=problem.model
    set_linear_precision(model,"mesh_tail")
    out=model.preprocess.layers[-1]
    block=model.blocks[0]
    last=model.blocks[-1]
    head,norm=last.ln_mlp2[-1],last.ln_mlp2[0]
    out.weight[11:22].zero_()
    out.bias[11:22].zero_()
    for b in model.blocks:
        for layer in (b.Attn.out_linear,b.ln_mlp1[1].layers[-1]):
            layer.weight[:22].zero_()
            layer.bias[:22].zero_()
        b.ln_mlp1[0].bias[:11].zero_()
        b.ln_mlp1[1].layers[0].weight[:,11:22].zero_()
        for layer in (b.Attn.in_project_x,b.Attn.in_project_fx):
            layer.weight[:,11:22].zero_()
    amplitude=4194304.
    out.bias[19]=amplitude
    out.bias[20]=-amplitude
    sref=amplitude*(2./head.in_features)**.5
    att=block.Attn
    dim=att.dim_head
    att.in_project_x.weight[:dim].zero_()
    att.in_project_x.bias[:dim].zero_()
    fx=att.in_project_fx
    fx.weight[:dim].zero_()
    fx.bias[:dim].zero_()
    normalization=block.ln_1
    normalization.bias[[0,10]]=0.
    fx.weight[0,10]=sref/(.1*normalization.weight[10])
    fx.weight[0,0]=-sref/(.1*normalization.weight[0])
    value=att.qkv_project.weight[2*dim:,0]
    chosen=value.abs().argmax().item()
    att.out_linear.weight[:,:dim].zero_()
    forces={}
    feature=getattr(model,"modela_drive_feature",None)
    for i,frame in problem.frames.items():
        forcing=frame.forcing
        if feature is not None:
            previous=(problem.frames[i-1].forcing if i-1 in problem.frames else problem.forcings[i])
            forcing=forcing+feature[0]*(drive_change(forcing,previous)-feature[1])
        forces[i]=float(forcing.double().mean()/problem.data.normalization.forcing_scale)
    lo,hi=min(forces.values()),max(forces.values())
    half=(hi-lo)/2; center=(hi+lo)/2
    if half==0.:
        half=1.
    att.out_linear.weight[21,chosen]=.1/(half*value[chosen])
    att.out_linear.bias[21]=-.1*center/half
    head.weight.zero_()
    for channel in range(4):
        head.weight[channel,6+channel]=sref/(.1*norm.weight[6+channel])
        head.weight[channel,0]=-sref/(.1*norm.weight[0])
        head.weight[channel,11+channel]=sref/(.006*norm.weight[11+channel])
        head.weight[channel,15+channel]=-sref/(.006*norm.weight[15+channel])
    head.bias.copy_(-(head.weight@norm.bias.double()))
    return sref,{i:(v-center)/half for i,v in forces.items()}


def time_functions(u):
    u=u.double()
    components=[torch.ones_like(u)]
    for shift in (-.7,.7):
        x=.9*u+shift
        components.append(.5*(1+torch.erf(x/math.sqrt(2)))+x*torch.exp(-.5*x.square())/math.sqrt(2*math.pi))
    return torch.stack(components,-1)

@torch.no_grad()
def build_geo(problem,count,positions,gap,psi,prior_gap=None):
    model=problem.model
    spatial_blocks=list(model.blocks[:-1])
    out=model.preprocess.layers[-1]
    k=psi.shape[-1]
    slots=slice(22,22+8*k)
    out.weight[slots].zero_();out.bias[slots].zero_()
    for b in model.blocks:
        for m in (b.Attn.out_linear,b.ln_mlp1[1].layers[-1]):
            m.weight[slots].zero_();m.bias[slots].zero_()
        for m in (b.Attn.in_project_x,b.Attn.in_project_fx,b.ln_mlp1[1].layers[0]):
            m.weight[:,slots].zero_()
    a,n=positions[0]
    frame=problem.frames[n]
    ctx=StepContext(n,problem.seeds[a-1],frame.forcing,problem.data.coordinates,dt=frame.dt,previous_forcing=problem.forcings[a])
    predict=lambda:_predict(model,ctx,problem.data.normalization,None,problem.physics.project)
    xyz=problem.data.normalization.model_inputs(ctx.previous,ctx.forcing,ctx.embedding)["embedding"][0].double()
    cumulative=torch.stack([psi[[j for j,(prefix,i) in enumerate(positions) if prefix==a and i<=n]].sum(0) for a,n in positions])
    q,temporal_singular,_=torch.linalg.svd(cumulative,full_matrices=False)
    q=q[:,temporal_singular>temporal_singular[0]*max(cumulative.shape)*torch.finfo(q.dtype).eps]
    residual=(q.T@gap.flatten(1)).reshape(q.shape[1],len(xyz),4).permute(1,0,2).reshape(len(xyz),-1)
    if prior_gap is not None:
        # 当前网络的原始监督残差补充新候选的残差，选点同时覆盖两条轨迹中的困难区域。
        prior = prior_gap.transpose(0,1).flatten(1)
        values, directions = torch.linalg.eigh(prior.T @ prior)
        keep = values > values[-1] * 1e-6
        prior = prior @ directions[:,keep]
        residual = torch.cat((residual / residual.norm().clamp_min(1e-15),
                              prior / prior.norm().clamp_min(1e-15)),1)
    anchors=torch.cat([p[0].double()/problem.scale.double() for p in problem.seeds.values()],1)
    history=anchors
    gathered=[]
    for b in spatial_blocks:
        norm=b.ln_mlp1[0]; first,last=b.ln_mlp1[1].layers[0],b.ln_mlp1[1].layers[-1]
        _,(latent,)=_capture(predict,(norm,))
        chosen=_choose_features(latent,history,torch.ones_like(latent[:,:1]),residual,xyz,count,norm,retain_from=0,adaptive_centers=prior_gap is not None)
        if chosen is None:raise RuntimeError("坐标特征选择缺少独立方向")
        first.weight[:count].zero_();first.weight[:count,:11].copy_(chosen)
        first.bias[:count].copy_(-(chosen@norm.bias[:11].double()))
        _,(hidden,)=_capture(predict,(last,))
        h=hidden[:,:count].contiguous()
        gathered.append(h)
        history=torch.cat((history,h),1)
    return torch.cat(gathered,1)

def propagate(mix,psi,positions,seeds):
    eye=torch.eye(4,dtype=mix.dtype,device=mix.device)
    seed_rows,operator=[],[]
    last_start=None
    for pos,(start,n) in enumerate(positions):
        w=psi[pos]
        if start!=last_start:
            state=seeds[start]
            cumulative=mix.new_zeros(mix.shape)
            last_start=start
        # 行场从右侧乘转移矩阵。每个空间位置共用相同的小矩阵。
        transition=eye+torch.einsum("l,lij->ij",w,mix)
        state=state@transition
        cumulative=cumulative@transition+w[:,None,None]*eye
        seed_rows.append(state)
        operator.append(cumulative.flatten(0,1))
    return torch.stack(seed_rows),torch.stack(operator).transpose(0,1).reshape(len(mix)*4,-1)

@torch.enable_grad()
def fit_conditional(problem,positions,geometry,fields,gap,psi,cutoff,goal):
    n=len(geometry)
    device=geometry.device
    u,s,v=torch.linalg.svd(geometry,full_matrices=False,driver="gesvd")
    keep=s>s[0]*cutoff
    u,s,v=u[:,keep],s[keep],v[keep]
    rank=len(s)
    anchors={a:p[0].double()/problem.scale.double() for a,p in ((a,problem.seeds[a-1]) for a,_ in problem.windows)}
    seed_matrix=torch.cat(list(anchors.values()),1)
    rest=seed_matrix-u@(u.T@seed_matrix)
    q,sr,_=torch.linalg.svd(rest,full_matrices=False)
    q=q[:,sr>sr[0]*max(rest.shape)*torch.finfo(sr.dtype).eps]
    bases=torch.cat((u,q),1)
    seeds={a:bases.T@seed/math.sqrt(n) for a,seed in anchors.items()}
    # 标签只参与场残差。真实的递推初值及中间状态完全由模型产生。
    reference_change=bases.T@gap/math.sqrt(n)
    base_coordinates=bases.T@fields/math.sqrt(n)
    orthogonal_gap=gap-bases@(bases.T@gap)
    orthogonal_base=fields-bases@(bases.T@fields)
    floors=(orthogonal_gap+orthogonal_base).square().mean(1)
    sq=math.sqrt(len(psi))
    tt,st,vt=torch.linalg.svd(psi,full_matrices=False)
    keep_time=st>st[0]*max(psi.shape)*torch.finfo(st.dtype).eps
    whitener=vt[keep_time].T*(sq/st[keep_time])
    psi=psi@whitener
    mix=torch.zeros((psi.shape[1],4,4),dtype=torch.float64,device=device,requires_grad=True)
    def coefficients():
        initial,operator=propagate(mix,psi,positions,seeds)
        residual=reference_change-(initial-base_coordinates)
        desired=residual[:,:rank].transpose(0,1).reshape(rank,-1)
        gram=operator@operator.T
        damping=torch.finfo(gram.dtype).eps*len(operator)*gram.diagonal().max().detach()
        coef=torch.linalg.solve(gram+torch.eye(len(gram),dtype=gram.dtype,device=device)*damping,operator@desired.T).T
        projected=(coef@operator).reshape(rank,len(positions),4).transpose(0,1)
        error=torch.cat((residual[:,:rank]-projected,residual[:,rank:]),1)
        return coef,error.square().sum(1)+floors
    opt=torch.optim.LBFGS([mix],lr=.5,max_iter=90,max_eval=130,tolerance_grad=1e-12,tolerance_change=1e-16,
                          line_search_fn="strong_wolfe",history_size=16)
    def objective():
        opt.zero_grad(set_to_none=True)
        _,err=coefficients()
        # 按原始数据损失计算，同时关注超过交接阈值的真实位置。
        value=err.mean()+torch.relu(err-goal**2).mean()+1e-10*mix.square().mean()
        value.backward()
        return value
    opt.step(objective)
    with torch.no_grad():
        coef,errors=coefficients()
        spatial=(v.T*(math.sqrt(n)/s))@coef
        weights=torch.einsum("djc,lj->dlc",spatial.reshape(len(spatial),whitener.shape[1],4),whitener)
        maps=torch.einsum("lij,kl->kij",mix,whitener)
        return weights,maps

@torch.no_grad()
def write_conditional(problem,weights,maps,count,sref):
    model=problem.model
    modes=len(maps);epsilon=.012
    for b,chunk in zip(model.blocks[:-1],weights.split(count),strict=True):
        layer=b.ln_mlp1[1].layers[-1]
        sl=slice(22,22+8*modes)
        layer.weight[sl].zero_();layer.bias[sl].zero_()
        layer.weight[22:22+4*modes,:count].copy_(chunk.flatten(1).T)
        layer.weight[22+4*modes:22+8*modes,:count].copy_(-chunk.flatten(1).T)
    last=model.blocks[-1];norm=last.ln_mlp1[0]
    first,second=last.ln_mlp1[1].layers[0],last.ln_mlp1[1].layers[-1]
    norm.bias[:22+4*modes].zero_()
    second.weight[11:19].zero_();second.bias[11:19].zero_()
    for l in range(modes):
        for c in range(4):
            z=first.weight.new_zeros(first.in_features,dtype=torch.float64)
            z[22+4*l+c]=1.
            z[6:10]=maps[l,:,c]/.1
            z[0]=-z.sum()
            for sign in (1.,-1.):
                j=(4*l+c)*2+int(sign<0)
                a=z*(sign*(epsilon if l else 1.))
                bias=0.
                if l:
                    a[21]+=.9/.1;a[0]-=.9/.1
                    bias=(-.7,.7)[l-1]
                first.weight[j].copy_(a*sref/norm.weight.double())
                first.bias[j]=bias-(first.weight[j].double()@norm.bias.double())
                coef=.003*sign/(2*epsilon if l else 1.)
                second.weight[11+c,j]=coef
                second.weight[15+c,j]=-coef


def protect_conditional(model,optimizer,count,modes):
    """固定已知几何和注意力汇总通路，允许共享空间系数、时间响应和四场输出头训练。"""
    for hook in getattr(model,"modela_geometry_hooks",()):
        hook.remove()
    last=model.blocks[-1]
    head=last.ln_mlp2[-1]
    first,second=last.ln_mlp1[1].layers[0],last.ln_mlp1[1].layers[-1]
    feedback="feedback_scales" in (getattr(model,"modela_conditional_readout",None) or {})
    spatial_end=22+8*modes+(32 if feedback else 0)
    hidden_end=8*modes+(64 if feedback else 0)
    open_parts={b.ln_mlp1[1].layers[-1].weight:(slice(22,spatial_end),slice(0,count))
                for b in model.blocks[:-1]}
    open_parts[first.weight]=(slice(0,hidden_end),slice(None))
    open_parts[first.bias]=(slice(0,hidden_end),)
    open_parts[second.weight]=(slice(11,19),slice(0,hidden_end))
    hooks=[]
    for p in model.parameters():
        if p is head.weight or p is head.bias:
            continue
        indices=open_parts.get(p)
        def restrict(gradient,indices=indices):
            masked=torch.zeros_like(gradient)
            if indices is not None:
                masked[indices].copy_(gradient[indices])
            return masked
        enabled=p.requires_grad
        p.requires_grad_(True)
        hooks.append(p.register_hook(restrict))
        p.requires_grad_(enabled)
        for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            if key in optimizer.state.get(p,{}):
                optimizer.state[p][key].copy_(restrict(optimizer.state[p][key]))
    model.modela_geometry_hooks=hooks


def recurrent_precision_state(model):
    tail = model.blocks[-1]
    layers = [tail.ln_mlp2[0],tail.ln_mlp2[-1]]
    for block in model.blocks:
        layers.extend((block.ln_mlp1[0],block.ln_mlp1[1].layers[0],block.ln_mlp1[1].layers[-1]))
    return [(layer,type(layer),layer.weight.dtype) for layer in layers]


@torch.no_grad()
def calibrate_pair(problem,optimizer,active,gate,controls,count,*,use_drive_change=False,adaptive_centers=False,
                   observe=None,candidate_guard=None):
    """一次候选覆盖两个完整自由窗口。重新前向检查后才提交共享参数。"""
    model=problem.model
    if not getattr(model,"modela_mesh_conditioned",False) or len(model.blocks)<2:
        return None
    before, incoming_fields, _ = problem.evaluate(active)
    baseline = problem.objective_components(before,active).sum().item()
    prior_gap = None
    if adaptive_centers:
        prior_gap = torch.stack([(problem.frames[n].target[0].double() - incoming_fields[a,b][n][0].double())
                                 / problem.scale.double() for a,b in problem.windows for n in range(a,b+1)])
    del incoming_fields
    def passes(v):
        return (v[:4].max().item() <= gate.data_rmse**2 and v[5].item() <= gate.physics_tolerance
                and v[7].item() <= gate.boundary_tolerance)
    previously_good = [key for key in active if passes(before[key])]
    def eligible(rows):
        value = problem.objective_components(rows,active).sum().item()
        improved = baseline - value > torch.finfo(problem.scale.dtype).eps * baseline
        return (math.isfinite(value) and improved and all(passes(rows[key]) for key in previously_good)
                and (candidate_guard is None or candidate_guard()))
    trial_updates = 0
    def record(rows, stage):
        if observe is not None:
            observe(trial_updates, stage, rows)
    flags=[p.requires_grad for p in model.parameters()]
    weights={name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
    old_mode=getattr(model,"modela_linear_precision","native")
    old_drive=getattr(model,"modela_drive_feature",None)
    precision = recurrent_precision_state(model)
    committed=False
    try:
        model.modela_drive_feature=None
        if use_drive_change:
            # 使用模型原有的激励增量选项。尺度仅由两个窗口的已知激励确定。
            deltas=[drive_change(f.forcing,problem.frames[i-1].forcing if i-1 in problem.frames else problem.forcings[i]).item()
                    for i,f in problem.frames.items()]
            lo,hi=min(deltas),max(deltas)
            if hi<=lo:
                return None
            model.modela_drive_feature=(float(problem.data.normalization.forcing_scale/(hi-lo)),(hi+lo)/2)
        if adaptive_centers:
            set_linear_precision(model,"mesh_recurrence")
        sref,drives=prepare_carriers(problem)
        _,traces,_=problem.evaluate(active)
        positions=[(a,n) for a,b in problem.windows for n in range(a,b+1)]
        fields=torch.stack([traces[a,b][n][0].double()/problem.scale.double()
                            for a,b in problem.windows for n in range(a,b+1)])
        gap=torch.stack([(problem.frames[n].target[0].double()-traces[a,b][n][0].double())/problem.scale.double()
                         for a,b in problem.windows for n in range(a,b+1)])
        psi=time_functions(problem.scale.new_tensor([drives[n] for a,n in positions],dtype=torch.float64))
        geometry=build_geo(problem,count,positions,gap,psi,prior_gap)
        del prior_gap
        full=count==model.blocks[0].ln_mlp1[1].layers[0].out_features
        values,maps=fit_conditional(problem,positions,geometry,fields,gap,psi,
                                    1e-7 if full else 1e-6,
                                    gate.data_rmse if len(active)==len(positions) else problem.interface.activate_rmse)
        write_conditional(problem,values,maps,count,sref)
        del geometry,values,gap,fields,traces
        trial_spec=dict(size=count,modes=len(maps),history_coefficients=maps.detach().cpu(),scale=sref,
                        candidate_shape=(count,use_drive_change,adaptive_centers))
        if active:
            from modela_window_feedback import wire_feedback
            # 在输出头仍保持原始配对通路时预留局部历史系数。零系数对应同一自由递推。
            seed_fields=torch.cat([problem.seeds[a-1][0].double()/problem.scale.double() for a,b in problem.windows])
            local_scales=seed_fields.square().mean(0).sqrt().clamp_min(1e-5)
            wire_feedback(problem,len(maps),sref,local_scales)
            trial_spec["feedback_scales"]=local_scales.detach().cpu()
        measured,trajectory,_=problem.evaluate(active)
        record(measured, "initial")
        if active:
            base=problem.objective_components(measured,active)
            for p in model.parameters():
                p.requires_grad_(False)
            problem.head.requires_grad_(True)
            joint_adjusted=False
            try:
                problem.damped_update(active,base,trajectory,controls,False,include_cold=True)
                joint_adjusted=True
            except StepNotAccepted:
                pass
            measured,_,_=problem.evaluate(active)
            if joint_adjusted:
                trial_updates += 1
                record(measured, "damped_head")
            from modela_window_feedback import refine_conditioned_pair
            while not joint_adjusted or not eligible(measured):
                previous_loss = problem.objective_components(measured,active).sum().item()
                result=refine_conditioned_pair(problem,optimizer,active,gate,controls,working_spec=trial_spec)
                if result is None:
                    break
                joint_adjusted=True
                measured,_,_=problem.evaluate(active)
                trial_updates += 1
                record(measured, "damped_shared")
                current_loss = problem.objective_components(measured,active).sum().item()
                if previous_loss-current_loss <= math.sqrt(torch.finfo(problem.scale.dtype).eps)*previous_loss:
                    break
            if not joint_adjusted:
                record(measured, "discarded")
                return None
        actual=problem.objective_components(measured,active).sum().item()
        if not eligible(measured):
            record(measured, "discarded")
            return None
        record(measured, "selected")
        optimizer.state.clear()
        model.modela_conditional_readout=trial_spec
        model.modela_mesh_levels=len(model.blocks)
        model.modela_geometry_unit_count=count
        model.modela_mesh_stabilized=True
        protect_conditional(model,optimizer,count,len(maps))
        change=math.sqrt(sum((p.detach().cpu().double()-weights[name].double()).square().sum().item()
                             for name,p in model.state_dict().items() if p.is_floating_point()))
        committed=True
        return dict(before=baseline,after=actual,size=count,change=change,candidate_updates=trial_updates,adaptive_centers=adaptive_centers,drive_basis="prescribed_change" if use_drive_change else "prescribed_amplitude")
    finally:
        for p,flag in zip(model.parameters(),flags,strict=True):
            p.requires_grad_(flag)
        if not committed:
            for layer,kind,dtype in precision:
                layer.__class__=kind
                layer.to(dtype=dtype)
            model.modela_linear_precision=old_mode
            model.modela_drive_feature=old_drive
            model.load_state_dict(weights)

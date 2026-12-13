"""在原 Transolver 的多个前馈块内共同优化场。正负成对的通道隔离局部场校正。"""
from types import SimpleNamespace
import math

import torch

from modela_constrained_readout import SharedHeadCorrection, spectral_matrices, violation_penalty
from modela_joint_readout import set_linear_precision


def contributing_layers(model,levels=None):
    levels=levels or getattr(model,"modela_mesh_levels",1)
    return [b.ln_mlp1[1].layers[-1] for b in model.blocks[-levels:]]


def pair_inverse(model):
    block=model.blocks[-1]
    coefficients=block.ln_mlp2[-1].weight.double()*block.ln_mlp2[0].weight.double()
    return torch.linalg.pinv(coefficients[:,11:15]-coefficients[:,15:19])


@torch.no_grad()
def _record_design(model,make_records,levels,size):
    layers=contributing_layers(model,levels)
    norm=model.blocks[-1].ln_mlp2[0]
    features=[[] for _ in layers]
    scales=[]
    # 滚动时把前面位置的特征移到主存。每个位置仍保留自己的前一帧。
    def remember(source,value):
        if source and source[-1].is_cuda:
            source[-1]=source[-1].cpu()
        source.append(value)
    def hidden_hook(index,args):
        h=args[0][0].detach()
        if index<len(layers)-1:
            h=h[:,:size].contiguous()
        remember(features[index],h)
    def norm_hook(_,args):
        x=args[0][0].detach().double()
        remember(scales,(x.var(1,unbiased=False,keepdim=True)+norm.eps).rsqrt())
    hooks=[layer.register_forward_pre_hook(lambda _,args,i=i:hidden_hook(i,args)) for i,layer in enumerate(layers)]
    hooks.append(norm.register_forward_pre_hook(norm_hook))
    try:
        rows=make_records()
    finally:
        for hook in hooks:
            hook.remove()
    matrices=[]
    device=layers[-1].weight.device
    staging="cpu" if len(rows)>1 else device
    for i in range(len(rows)):
        parts=[h[i].to(device=device,dtype=torch.float64) for h in features]
        factor=scales[i].to(device)
        matrix=torch.cat((*parts,torch.ones_like(factor)),dim=1)*factor
        matrices.append(matrix.to(staging))
    return rows,matrices


def _origins(layers,size):
    # 早期块只改变分配给局部几何的列。最后块另包含原有的动态特征和偏置。
    return [(layer.weight[11:19,:size].clone(),None) if i<len(layers)-1 else
            (layer.weight[11:19].clone(),layer.bias[11:19].clone()) for i,layer in enumerate(layers)]


@torch.no_grad()
def _assign(layers,size,base,inverse,theta,fraction=1.):
    delta=(inverse@theta)*fraction
    start=0
    for i,(layer,(w,b)) in enumerate(zip(layers,base,strict=True)):
        width=size if i<len(layers)-1 else layer.in_features
        move=delta[:,start:start+width]
        layer.weight[11:15,:width].copy_(w[:4]+move)
        layer.weight[15:19,:width].copy_(w[4:]-move)
        if b is not None:
            layer.bias[11:15].copy_(b[:4]+delta[:,-1])
            layer.bias[15:19].copy_(b[4:]-delta[:,-1])
        start+=width


@torch.no_grad()
def multilevel_data_step(model,make_records,scale,shares,handoff,*,full=False,levels=None,size=None):
    from modela_data_readout import ridge_coefficients
    levels=levels or model.modela_mesh_levels
    size=size or model.modela_geometry_unit_count
    layers=contributing_layers(model,levels)
    rows,matrices=_record_design(model,make_records,levels,size)
    if len(rows)!=1:
        raise ValueError("单步数据校正需要一个物理时步")
    row,design=rows[0],matrices[0]
    u,s,v=torch.linalg.svd(design,full_matrices=False,driver="gesvd")
    keep=s>s[0]*max(design.shape)*torch.finfo(s.dtype).eps
    u,s,v=u[:,keep],s[keep],v[keep]
    gap=((row.target.double()-row.field.double())/scale.double())[0]
    response=gap.T@u
    floor=(gap-u@response.T).square().mean(0)
    theta=(response/s)@v if full else ridge_coefficients(response,s,v,floor,len(gap),.8*handoff,row.field.dtype)
    inverse=pair_inverse(model)
    origins=_origins(layers,size)
    initial=(gap.square().mean(0)*shares.double()).sum().item()
    fraction,committed=1.,False
    try:
        while fraction>=torch.finfo(torch.float32).eps:
            _assign(layers,size,origins,inverse,theta,fraction)
            field=make_records()[0].field
            mse=((row.target.double()-field.double())/scale.double()).square().mean((0,1))
            value=(mse*shares.double()).sum().item()
            if math.isfinite(value) and initial-value>torch.finfo(row.field.dtype).eps*initial:
                committed=True
                return fraction,floor.sqrt().tolist()
            fraction*=.5
        return 0.,floor.sqrt().tolist()
    finally:
        if not committed:
            _assign(layers,size,origins,inverse,theta,0.)


@torch.no_grad()
def multilevel_joint_step(model,optimizer,make_records,physics,interface,scale,gate,controls,*,levels=None,size=None):
    record_native_fit=levels is None
    levels=levels or model.modela_mesh_levels
    size=size or model.modela_geometry_unit_count
    layers=contributing_layers(model,levels)
    rows,matrices=_record_design(model,make_records,levels,size)
    width=matrices[0].shape[1]
    basis=spectral_matrices(matrices,layers[-1].weight.device)
    del matrices
    problem=SharedHeadCorrection(rows,physics,interface,scale,gate,basis)
    if record_native_fit and len(rows)==1:
        a=basis[0][0]
        residual=((rows[0].target.double()-rows[0].field.double())/scale.double())[0]
        unexplained=residual-a@(a.T@residual/len(a))
        interface.mesh_data_floor=unexplained.square().mean(0).sqrt().tolist()
    origins=_origins(layers,size)
    inverse=pair_inverse(model)
    proxy=SimpleNamespace(weight=inverse.new_zeros((len(scale),width-1)),bias=inverse.new_zeros(len(scale)))
    def rollout():
        theta=torch.cat((proxy.weight,proxy.bias[:,None]),1)
        _assign(layers,size,origins,inverse,theta)
        return [r.field for r in make_records()]
    committed=False
    try:
        fraction,_=problem.feasible_step(proxy,rollout,controls)
        if not fraction:
            rollout()
            fraction,_=problem.update(proxy,rollout,controls)
        if not fraction:
            return None
        value,passed=problem.merit(rollout())
        if record_native_fit and len(rows)==1:
            interface.native_failed_gate=not passed
        delta=inverse@torch.cat((proxy.weight,proxy.bias[:,None]),1)
        for layer in layers:
            optimizer.state.pop(layer.weight,None)
        optimizer.state.pop(layers[-1].bias,None)
        committed=True
        return dict(lr=0.,fraction=fraction,rank=basis[1].shape[1],change=math.sqrt(2.)*delta.norm().item(),merit=value)
    finally:
        if not committed:
            _assign(layers,size,origins,inverse,torch.cat((proxy.weight,proxy.bias[:,None]),1),0.)


@torch.no_grad()
def _fit_history_readout(head,norm,final,scale,target,predict):
    normalized=norm(final).double()
    origin=(normalized[:,:1]-norm.bias[:1])/norm.weight[:1]
    history=(normalized[:,6:10]-norm.bias[6:10])/norm.weight[6:10]-origin
    design=torch.cat((history,torch.ones_like(origin)),1)
    gap=((target.double()-predict()[1].double())/scale.double())[0]
    u,s,v=torch.linalg.svd(design,full_matrices=False,driver="gesvd")
    keep=s>s[0]*max(design.shape)*torch.finfo(s.dtype).eps
    coeff=((gap.T@u[:,keep])/s[keep])@v[keep]
    change=torch.zeros_like(head.weight)
    change[:,6:10]=coeff[:,:4]/norm.weight[6:10]
    change[:,0]=-coeff[:,:4].sum(1)/norm.weight[0]
    head.weight.add_(change)
    head.bias.add_(coeff[:,-1]-change@norm.bias.double())


@torch.no_grad()
def expand_mesh_basis(model,optimizer,make_records,physics,interface,scale,gate,controls,levels,*,spatial_increment=False,units=None,
                      data_handoff=None,data_shares=None,adaptive_centers=False):
    from modela_mesh_features import _capture,preserve_mesh_coordinates
    from modela_adaptive_mesh import _choose_features
    original=make_records()
    if len(original)!=1 or (data_handoff is None and not original[0].joint) or not 2<=levels<=len(model.blocks):
        return None
    row=original[0]
    block=model.blocks[-1]
    norm_out,head=block.ln_mlp2[0],block.ln_mlp2[-1]
    blocks=list(model.blocks[-levels:])
    width=block.ln_mlp1[1].layers[0].out_features
    size=width//2 if units is None else int(units)
    if not 1<=size<=width:
        raise ValueError("局部单元数超过原前馈层宽度")
    old_mode=getattr(model,"modela_linear_precision","native")
    precision_layers=(norm_out,head,block.ln_mlp1[1].layers[-1])
    precision=[(type(m),m.weight.dtype) for m in precision_layers]
    weights={p:p.detach().clone() for p in model.parameters()}
    moments=dict(optimizer.state)
    def assess(r):
        mse=((r.field-r.target)/scale).square().mean((0,1))
        if data_handoff is not None:
            value=(mse*data_shares).sum().item()
            return value,0.,max(0.,mse.max().sqrt().item()-data_handoff)
        term=physics(r.field,r.context)
        j=interface.window_loss(r.index,r.field,r.context.previous)
        return ((mse.mean()+term.loss+term.boundary_loss+interface.coefficient*j).item(),
                j.item(),violation_penalty(mse,term,physics,gate).item())
    initial,j_before,_=assess(row)
    committed=False
    try:
        set_linear_precision(model,"mesh_tail")
        out=model.preprocess.layers[-1]
        out.weight[11:21].zero_()
        out.bias[11:21].zero_()
        for b in model.blocks:
            for layer in (b.Attn.out_linear,b.ln_mlp1[1].layers[-1]):
                layer.weight[11:21].zero_()
                layer.bias[11:21].zero_()
            b.ln_mlp1[1].layers[0].weight[:,11:21].zero_()
            for name in ("in_project_x","in_project_fx"):
                projection=getattr(b.Attn,name,None)
                if projection is not None:
                    projection.weight[:,11:21].zero_()
        for b in blocks:
            b.ln_mlp1[1].layers[-1].weight[:,:size].zero_()
        last=block.ln_mlp1[1].layers[-1]
        last.weight[:11].zero_()
        last.bias[:11].zero_()
        predict=lambda:(None,make_records()[0].field)
        # 两个已有偏置固定末端归一化尺度，历史场仍来自上一帧网络前向。
        _,(native,)=_capture(predict,(norm_out,))
        deviation=(native.var(1,unbiased=False)+norm_out.eps).sqrt()
        amplitude=math.sqrt(head.in_features/2)*deviation.max().item()/torch.finfo(row.field.dtype).eps**(1/3)
        carrier=out if spatial_increment else last
        carrier.bias[19]=amplitude
        carrier.bias[20]=-amplitude
        if spatial_increment:
            for b in blocks:
                b.ln_mlp1[0].bias[:11].zero_()
            tail_first=block.ln_mlp1[1].layers[0]
            tail_first.weight[size:].zero_()
            tail_first.bias[size:].zero_()
        _,features=_capture(predict,(*[b.ln_mlp1[0] for b in blocks],last,norm_out))
        latents,h,final=features[:-2],features[-2],features[-1]
        std=(final.var(1,unbiased=False,keepdim=True)+norm_out.eps).sqrt()
        typical=std.median()
        head.weight.zero_()
        for c in range(4):
            head.weight[c,6+c]=typical/(.1*norm_out.weight[6+c])
            head.weight[c,0]=-typical/(.1*norm_out.weight[0])
            head.weight[c,11+c]=typical/(.006*norm_out.weight[11+c])
            head.weight[c,15+c]=-typical/(.006*norm_out.weight[15+c])
        head.bias.copy_(-(head.weight@norm_out.bias.double()))
        if not spatial_increment:
            _fit_history_readout(head,norm_out,final,scale,row.target,predict)
        error=((row.target.double()-predict()[1].double())/scale.double())[0]
        xyz=row.context.embedding[0]
        low,high=xyz.amin(0),xyz.amax(0)
        radius=(high-low)/2
        points=((xyz-(high+low)/2)/radius.masked_fill(radius==0,1)).double()
        norm_in=block.ln_mlp1[0]
        sequential=levels*size>2048
        if sequential:
            retained=torch.cat((h[:,size:],torch.zeros_like(h[:,:1])),1)
        else:
            selected=_choose_features(latents[-1],h,std,error,points,levels*size,norm_in,
                                      retain_from=size,adaptive_centers=adaptive_centers)
            if selected is None:
                return None
            last_gain=2.*(latents[-1].var(1,unbiased=False)+norm_in.eps).sqrt().median()/.1
            directions=selected*norm_in.weight[:11].double()/last_gain
        for i,(b,latent) in enumerate(zip(blocks,latents,strict=True)):
            nlayer,first=b.ln_mlp1[0],b.ln_mlp1[1].layers[0]
            if sequential:
                assigned=_choose_features(latent,retained,std,error,points,size,nlayer,
                                          retain_from=0,adaptive_centers=adaptive_centers)
                if assigned is None:
                    return None
            else:
                gain=2.*(latent.var(1,unbiased=False)+nlayer.eps).sqrt().median()/.1
                assigned=directions[i::levels]*gain/nlayer.weight[:11].double()
            first.weight[:size].zero_()
            first.weight[:size,:11].copy_(assigned)
            first.bias[:size].copy_(-(assigned@nlayer.bias[:11].double()))
            if sequential:
                _,(new_hidden,)=_capture(predict,(b.ln_mlp1[1].layers[-1],))
                retained=torch.cat((retained,new_hidden[:,:size]),1)
        shares=torch.ones_like(scale)/len(scale) if data_shares is None else data_shares
        goal=gate.data_rmse if data_handoff is None else data_handoff
        fraction,floor=multilevel_data_step(model,make_records,scale,shares,goal,full=True,levels=levels,size=size)
        if data_handoff is None:
            result=multilevel_joint_step(model,optimizer,make_records,physics,interface,scale,gate,controls,
                                         levels=levels,size=size)
            if result is None:
                return None
        else:
            result=dict(fraction=fraction,floor=floor,lr=0.,rank=levels*size)
        value,j,excess=assess(make_records()[0])
        if excess!=0. or value>=initial or j>j_before:
            return None
        optimizer.state.clear()
        model.modela_mesh_levels=levels
        model.modela_mesh_stabilized=True
        model.modela_spatial_increment=spatial_increment
        preserve_mesh_coordinates(model,optimizer,model.modela_mesh_input_neurons,size,levels)
        result.update(spatial_units=levels*size,merit=value)
        committed=True
        return result
    finally:
        if not committed:
            for m,(kind,dtype) in zip(precision_layers,precision,strict=True):
                m.__class__=kind
                m.to(dtype=dtype)
            for p,old in weights.items():
                p.copy_(old)
            optimizer.state.clear()
            optimizer.state.update(moments)
            model.modela_linear_precision=old_mode


@torch.no_grad()
def _restore_recurrent_geometry(model, optimizer, make_records, physics, interface, scale, gate, controls):
    from modela_recurrent_calibration import calibrate_pair
    from modela_window_strategy import PairedRollout

    row = make_records()[0]
    index, ctx = row.index, row.context
    frame = SimpleNamespace(index=index, forcing=ctx.forcing, target=row.target, dt=ctx.dt)
    problem = PairedRollout(model, interface.data, physics, interface, {index: frame}, ((index, index),),
                            {index-1: ctx.previous}, {index: ctx.previous_forcing}, 1)
    problem.gate = gate
    active = {(index, index): 0}

    def metrics(record):
        mse = ((record.field-record.target)/scale).square().mean((0, 1))
        terms = physics(record.field, record.context)
        current = interface.window_loss(index, record.field, ctx.previous)
        values = torch.cat((mse, torch.stack((terms.metric, terms.boundary_metric, current))))
        return values, violation_penalty(mse, terms, physics, gate).item()

    initial, _ = metrics(row)

    def preserves_accuracy():
        measured, violation = metrics(make_records()[0])
        return violation == 0 and bool((measured <= initial).all().item())

    width = model.blocks[0].ln_mlp1[1].layers[0].out_features
    for count in dict.fromkeys((width//4, width//2, width)):
        result = calibrate_pair(problem, optimizer, active, gate, controls, count,
                                adaptive_centers=True, candidate_guard=preserves_accuracy)
        if result is not None:
            return dict(change=result["change"], recurrent_updated=True,
                        recovery="single-frame native recurrent correction")
    return None


@torch.no_grad()
def restore_stalled_single(model, optimizer, make_records, physics, interface, scale, gate, controls):
    """现有 Adam 和阻尼读出停滞时，先调现有偏置，再尝试重选空间单元。"""
    from modela_bias_recovery import correct_stalled_bias
    already_used_bias = getattr(interface, "last_bias_recovery_at", -1) >= 0
    if not already_used_bias:
        result = correct_stalled_bias(model, optimizer, make_records, physics, interface, scale, gate, controls)
        if result is not None:
            return result
    result = _restore_recurrent_geometry(model, optimizer, make_records, physics, interface, scale, gate, controls)
    if result is not None:
        return result
    if already_used_bias:
        result = correct_stalled_bias(model, optimizer, make_records, physics, interface, scale, gate, controls)
        if result is not None:
            return result
    depth = len(model.blocks)
    width = model.blocks[-1].ln_mlp1[1].layers[0].out_features
    used = model.modela_geometry_unit_count
    for count in dict.fromkeys((used, width)):
        result = expand_mesh_basis(model, optimizer, make_records, physics, interface, scale, gate,
                                   controls, depth, spatial_increment=True,
                                   units=count, adaptive_centers=True)
        if result is not None:
            result["recovery"] = "residual-selected spatial units"
            return result
    return None

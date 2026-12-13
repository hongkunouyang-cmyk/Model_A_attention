"""用原 Transolver 的现有权重表达网格坐标与历史场，为联合训练提供跨时步可复用的特征。"""
import math

import torch

from modela_constrained_readout import violation_penalty
from modela_joint_readout import set_linear_precision
from modela_native_mlp_update import correct_last_mlp
from modela_spatial_update import _centers


@torch.no_grad()
def _capture(predict, modules):
    saved = [[] for module in modules]
    hooks = [module.register_forward_pre_hook(lambda _,args,k=k: saved[k].append(args[0][0].detach().double()))
             for k,module in enumerate(modules)]
    try:
        field = predict()[1]
    finally:
        for hook in hooks:
            hook.remove()
    return field,[s[0] for s in saved]


@torch.no_grad()
def fit_mesh_data(model, predict, target, scale, shares, handoff, *, full=False):
    if getattr(model,"modela_mesh_levels",1)>=2:
        from types import SimpleNamespace
        from modela_multilevel import multilevel_data_step
        def records():
            return [SimpleNamespace(field=predict()[1],target=target)]
        return multilevel_data_step(model,records,scale,shares,handoff,full=full)
    block = model.blocks[-1]
    last,ln,head = block.ln_mlp1[1].layers[-1],block.ln_mlp2[0],block.ln_mlp2[-1]
    field,(h,x) = _capture(predict,(last,ln))
    sd = (x.var(1,unbiased=False,keepdim=True)+ln.eps).sqrt()
    design = torch.cat((h,torch.ones_like(h[:,:1])),1)/sd
    u,s,v = torch.linalg.svd(design,full_matrices=False,driver="gesvd")
    keep = s>s[0]*max(design.shape)*torch.finfo(s.dtype).eps
    u,s,v = u[:,keep],s[keep],v[keep]
    gap = ((target.double()-field.double())/scale.double())[0]
    response = gap.T@u
    floor = (gap-u@response.T).square().mean(0)
    if full:
        theta = (response/s)@v
    else:
        # 保留旧权重，求达到数据交接精度所需的小幅校正。
        from modela_data_readout import ridge_coefficients
        theta = ridge_coefficients(response,s,v,floor,len(gap),.8*handoff,field.dtype)
    c = head.weight.double()*ln.weight.double()
    change = torch.linalg.pinv(c-c.mean(1,keepdim=True))@theta
    w,b = last.weight.clone(),last.bias.clone()
    original = (gap.square().mean(0)*shares.double()).sum().item()
    fraction,committed = 1.,False
    try:
        while fraction>=torch.finfo(torch.float32).eps:
            last.weight.copy_(w+fraction*change[:,:-1])
            last.bias.copy_(b+fraction*change[:,-1])
            trial = ((predict()[1].double()-target.double())/scale.double()).square().mean((0,1))
            value = (trial*shares.double()).sum().item()
            if math.isfinite(value) and original-value>torch.finfo(field.dtype).eps*original:
                committed = True
                return fraction,floor.sqrt().tolist()
            fraction *= .5
        return 0.,floor.sqrt().tolist()
    finally:
        if not committed:
            last.weight.copy_(w)
            last.bias.copy_(b)


def preserve_mesh_coordinates(model, optimizer, neurons, spatial_units=None, levels=None):
    """保持已知坐标与原历史输入的通路，同时让同一网络的其余权重继续训练。"""
    for hook in getattr(model,"modela_geometry_hooks",()):
        hook.remove()
    block=model.blocks[-1]
    inp,out=model.preprocess.layers[0],model.preprocess.layers[-1]
    device=inp.weight.device
    channels=torch.arange(11,device=device)
    inputs=torch.as_tensor(neurons,device=device,dtype=torch.long)
    size=spatial_units or block.ln_mlp1[1].layers[0].out_features//2
    local=torch.arange(size,device=device)
    model.modela_geometry_unit_count=size
    levels=levels or getattr(model,"modela_mesh_levels",1)
    model.modela_mesh_levels=levels
    end=21 if getattr(model,"modela_mesh_stabilized",False) else 19
    isolated=torch.arange(end,device=device) if levels>=2 else channels
    outputs=[(inp,inputs),(out,isolated)]
    outputs.extend((b.Attn.out_linear,isolated) for b in model.blocks)
    outputs.extend((b.ln_mlp1[1].layers[-1],isolated) for b in model.blocks[:-1])
    for b in model.blocks[-levels:]:
        fixed=local
        if b is block and getattr(model,"modela_spatial_increment",False):
            fixed=torch.arange(b.ln_mlp1[1].layers[0].out_features,device=device)
        outputs.extend(((b.ln_mlp1[0],channels),(b.ln_mlp1[1].layers[0],fixed)))
    columns=[]
    if levels>=2:
        pairs=torch.arange(11,end,device=device)
        outputs.append((block.ln_mlp1[1].layers[-1],pairs))
        for b in model.blocks:
            columns.append((b.ln_mlp1[1].layers[0].weight,1,pairs))
            for name in ("in_project_x","in_project_fx"):
                projection=getattr(b.Attn,name,None)
                if projection is not None:
                    columns.append((projection.weight,1,pairs))
    masks=[(p,0,rows) for module,rows in outputs for p in (module.weight,module.bias)]
    hooks=[]
    for param,dim,indices in masks+columns:
        def mask(gradient,dim=dim,indices=indices):
            return gradient.index_fill(dim,indices,0.)
        was_enabled=param.requires_grad
        param.requires_grad_(True)
        hooks.append(param.register_hook(mask))
        param.requires_grad_(was_enabled)
        state=optimizer.state.get(param,{})
        for key in ("exp_avg","exp_avg_sq","max_exp_avg_sq"):
            if key in state:
                state[key].index_fill_(dim,indices,0.)
    model.modela_geometry_hooks=hooks
    model.modela_mesh_input_neurons=inputs.tolist()


@torch.no_grad()
def initialize_mesh_weights(model, optimizer, make_records, physics, interface, scale, gate, controls):
    rows = make_records()
    if len(rows)!=1 or not rows[0].joint:
        return None
    row = rows[0]
    block = model.blocks[-1]
    inp,out = model.preprocess.layers[0],model.preprocess.layers[-1]
    first,last = block.ln_mlp1[1].layers[0],block.ln_mlp1[1].layers[-1]
    norm_in,norm_out,head = block.ln_mlp1[0],block.ln_mlp2[0],block.ln_mlp2[-1]
    if inp.in_features!=8 or head.out_features!=4 or inp.out_features<16 or last.out_features<11:
        return None
    mode = getattr(model,"modela_linear_precision","native")
    modules = list(dict.fromkeys([inp,out,first,last,head]+[m for b in model.blocks
                                      for m in (b.Attn.out_linear,b.ln_mlp1[1].layers[-1])]))
    snapshots = [(type(m),m.weight.dtype,m.weight.clone(),m.bias.clone()) for m in modules]
    states = {p:optimizer.state[p] for m in modules for p in m.parameters() if p in optimizer.state}
    mse = ((row.field-row.target)/scale).square().mean((0,1))
    term = physics(row.field,row.context)
    initial_current = interface.window_loss(row.index,row.field,row.context.previous)
    base = (mse.mean()+term.loss+term.boundary_loss+interface.coefficient*initial_current).item()
    merit = base+violation_penalty(mse,term,physics,gate).item()
    committed = False
    try:
        set_linear_precision(model,"last_hidden_and_head")
        predict = lambda: (None,make_records()[0].field)
        _,(features,) = _capture(predict,(out,))
        slots = torch.arange(11,device=inp.weight.device)
        neurons = out.weight.double().norm(dim=0).argsort()[:16]
        out.bias.add_((features[:,neurons]@out.weight[:,neurons].double().T).mean(0))
        out.weight[:,neurons]=0.
        inp.weight[neurons]=0.
        inp.bias[neurons]=0.
        a, amplitude = .05,.1
        for i in range(8):
            inp.weight[neurons[2*i],i]=a
            inp.weight[neurons[2*i+1],i]=-a
        out.weight[slots]=0.
        out.bias[slots]=0.
        out.bias[1]=amplitude
        # 每对 GELU 单元的差精确表达一个原输入。偶部在已知坐标范围上表达平方项。
        for i in range(8):
            slot=2+i if i<3 else 3+i
            out.weight[slot,neurons[2*i]]=amplitude/a
            out.weight[slot,neurons[2*i+1]]=-amplitude/a
        out.weight[5,neurons[:6]]=amplitude*math.sqrt(math.pi/2)/(a*a)
        for b in model.blocks:
            for layer in (b.Attn.out_linear,b.ln_mlp1[1].layers[-1]):
                layer.weight[slots]=0.
                layer.bias[slots]=0.
        _,(x,) = _capture(predict,(norm_in,))
        typical = (x.var(1,unbiased=False)+norm_in.eps).sqrt().median()
        xyz = row.context.embedding[0]
        low,high=xyz.amin(0),xyz.amax(0)
        radius=(high-low)/2
        points=((xyz-(high+low)/2)/radius.masked_fill(radius==0,1)).double()
        size=first.out_features//2
        if size>=len(points) or size<12:
            return None
        centers,width=_centers(points,size)
        rad=(1.55*width).square()[:,None]
        directions=points.new_zeros((size,len(slots)))
        directions[:,1]=(1.-centers.square().sum(1,keepdim=True)/rad)[:,0]
        directions[:,2:5]=2.*centers/rad
        directions[:,5]=-1./rad[:,0]
        directions[:,0]=-directions.sum(1)
        weights=(2.*typical/amplitude)*directions/norm_in.weight[slots].double()
        first.weight[:size].zero_()
        first.weight[:size,slots]=weights.to(first.weight)
        first.bias[:size].copy_(-(weights@norm_in.bias[slots].double()))
        last.weight[:,:size].zero_()
        _,(x,) = _capture(predict,(norm_out,))
        typical=(x.var(1,unbiased=False)+norm_out.eps).sqrt().median()
        head.weight.zero_()
        for j in range(4):
            head.weight[j,6+j]=typical/(amplitude*norm_out.weight[6+j])
            head.weight[j,0]=-typical/(amplitude*norm_out.weight[0])
        head.bias.copy_(-(head.weight@norm_out.bias.double()))
        fit_mesh_data(model,predict,row.target,scale,torch.ones_like(scale)/len(scale),gate.data_rmse,full=True)
        result = correct_last_mlp(model,optimizer,make_records,physics,interface,scale,gate,controls)
        if result is None:
            return None
        trial = make_records()[0]
        ms = ((trial.field-trial.target)/scale).square().mean((0,1))
        terms = physics(trial.field,trial.context)
        current = interface.window_loss(trial.index,trial.field,trial.context.previous)
        actual=(ms.mean()+terms.loss+terms.boundary_loss+interface.coefficient*current).item()
        if (violation_penalty(ms,terms,physics,gate).item()!=0 or actual>=merit or
                actual>base or current.item()>initial_current.item()):
            return None
        for m in modules:
            optimizer.state.pop(m.weight,None)
            optimizer.state.pop(m.bias,None)
        preserve_mesh_coordinates(model,optimizer,neurons)
        model.modela_mesh_conditioned=True
        result.update(spatial_units=size,merit=actual)
        committed = True
        return result
    finally:
        if not committed:
            for m,(kind,dtype,w,b) in zip(modules,snapshots,strict=True):
                m.__class__=kind
                m.to(dtype=dtype)
                m.weight.copy_(w)
                m.bias.copy_(b)
                for p in m.parameters():
                    if p in states:
                        optimizer.state[p]=states[p]
            model.modela_linear_precision=mode

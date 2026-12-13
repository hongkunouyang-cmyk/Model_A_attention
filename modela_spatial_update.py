"""当固定特征不能验收时，用已知网格校准原前馈块中的部分 GELU 单元。"""
import math
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from modela_constrained_readout import SharedHeadCorrection, spectral_matrices
from modela_joint_readout import set_linear_precision


def _centers(points, size, priority=None):
    xyz = points.detach().cpu().numpy()
    indices = np.empty(size,dtype=np.int64)
    distance = np.full(len(xyz),np.inf)
    weights = None
    if priority is None:
        indices[0] = np.argmin(np.square(xyz-xyz.mean(0)).sum(1))
    else:
        magnitude = priority.detach().double().cpu().numpy()
        weights = .25 + np.sqrt(magnitude / max(magnitude.mean(), np.finfo(float).tiny))
        indices[0] = np.argmax(weights)
    for i in range(size-1):
        distance = np.minimum(distance,np.square(xyz-xyz[indices[i]]).sum(1))
        indices[i+1] = distance.argmax() if weights is None else np.argmax(distance * weights)
    chosen = xyz[indices]
    width = cKDTree(chosen).query(chosen,k=min(12,size))[0][:,-1]
    return points[indices],points.new_tensor(width).clamp_min(torch.finfo(points.dtype).eps)


@torch.no_grad()
def _regression(x, y, cutoff):
    u,s,v = torch.linalg.svd(x,full_matrices=False,driver="gesvd")
    keep = s>s[0]*cutoff
    return (v[keep].T/s[keep])@(u[:,keep].T@y)


@torch.no_grad()
def calibrate_spatial_units(model, optimizer, make_records, physics, interface, scale, gate, controls):
    original_rows = make_records()
    if len(original_rows)!=1 or not original_rows[0].joint:
        return None
    block = model.blocks[-1]
    first, last = block.ln_mlp1[1].layers[0], block.ln_mlp1[1].layers[-1]
    ln, head = block.ln_mlp2[0], block.ln_mlp2[-1]
    size = first.out_features//2
    if size<12 or size>=len(original_rows[0].context.embedding[0]):
        return None
    mode = getattr(model,"modela_linear_precision","native")
    layers = (first,last,head)
    saved = [(type(m),m.weight.dtype,m.weight.clone(),m.bias.clone()) for m in layers]
    def restore_values():
        for m,(_,_,w,b) in zip(layers,saved,strict=True):
            m.weight.copy_(w)
            m.bias.copy_(b)
    def capture(modules):
        seen = [[] for m in modules]
        handles = [m.register_forward_pre_hook(lambda _,args,k=k: seen[k].append(args[0][0].detach().double()))
                   for k,m in enumerate(modules)]
        try:
            rows = make_records()
        finally:
            for h in handles:
                h.remove()
        return rows,[values[0] for values in seen]
    committed = False
    try:
        set_linear_precision(model,"last_hidden_and_head")
        rows,(x,h) = capture((first,last))
        prior = rows[0].field
        coords = rows[0].context.embedding[0]
        low,high = coords.amin(0),coords.amax(0)
        radius = (high-low)/2
        points = ((coords-(low+high)/2)/radius.masked_fill(radius==0,1)).double()
        geometry = torch.cat((torch.ones_like(points[:,:1]),points,points.square().sum(1,keepdim=True)),1)
        affine = torch.cat((x,torch.ones_like(x[:,:1])),1)
        decoder = _regression(affine,geometry,1e-8)
        centers,width = _centers(points,size)
        retained = torch.cat((h[:,size:],torch.ones_like(h[:,:1])),1)
        # 原网络隐藏响应的近似只用原权重和前向激活。
        lost = h[:,:size]@last.weight[:,:size].double().T
        transfer = _regression(retained,lost,1e-9)
        for span in (.7,1.3):
            restore_values()
            rad = (width*span).square()[:,None]
            coeff = torch.cat((1.-centers.square().sum(1,keepdim=True)/rad,2*centers/rad,-1./rad),1)
            encoded = coeff@decoder.T
            first.weight[:size].copy_(encoded[:,:-1])
            first.bias[:size].copy_(encoded[:,-1])
            last.weight[:,:size].zero_()
            last.weight[:,size:].add_(transfer[:-1].T)
            last.bias.add_(transfer[-1])
            transported,(f,) = capture((head,))
            gap = (prior.double()-transported[0].field.double())[0]/scale.double()
            adjustment = _regression(torch.cat((f,torch.ones_like(f[:,:1])),1),gap,1e-7).T
            head.weight.add_(adjustment[:,:-1])
            head.bias.add_(adjustment[:,-1])
            current,(active,latent) = capture((last,ln))
            std = (latent.var(1,unbiased=False,keepdim=True)+ln.eps).sqrt()
            design = torch.cat((active[:,:size],torch.ones_like(active[:,:1])),1)/std
            basis = spectral_matrices([design])
            problem = SharedHeadCorrection(current,physics,interface,scale,gate,basis)
            baseline,was_passed = problem.merit([original_rows[0].field])
            kernel = head.weight.double()*ln.weight.double()
            inverse = torch.linalg.pinv(kernel-kernel.mean(1,keepdim=True))
            head_space = SimpleNamespace(weight=design.new_zeros((len(scale),size)),bias=design.new_zeros(len(scale)))
            origin_w, origin_b = last.weight[:,:size].clone(),last.bias.clone()
            def rollout():
                last.weight[:,:size].copy_(origin_w+inverse@head_space.weight)
                last.bias.copy_(origin_b+inverse@head_space.bias)
                return [r.field for r in make_records()]
            fraction,change = problem.feasible_step(head_space,rollout,controls,baseline)
            if not fraction:
                last.weight[:,:size].copy_(origin_w)
                last.bias.copy_(origin_b)
                fraction,change = problem.update(head_space,rollout,controls)
            if not fraction:
                continue
            value,passed = problem.merit(rollout())
            if not passed or not value<baseline:
                continue
            for module in layers:
                optimizer.state.pop(module.weight,None)
                optimizer.state.pop(module.bias,None)
            committed = True
            change = sum((m.weight-w).double().square().sum().item()+(m.bias-b).double().square().sum().item()
                         for m,(_,_,w,b) in zip(layers,saved,strict=True))
            return dict(lr=0.,fraction=fraction,rank=basis[1].shape[1],change=math.sqrt(change),
                        merit=value,spatial_units=size)
        return None
    finally:
        if not committed:
            for m,(cls,dtype,_,_) in zip(layers,saved,strict=True):
                m.__class__ = cls
                m.to(dtype=dtype)
            restore_values()
            model.modela_linear_precision = mode

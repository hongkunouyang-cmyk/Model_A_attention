"""在原输出层不足以验收时，用真实联合损失调节最后一个前馈块的原有线性层。"""
import math
from types import SimpleNamespace

import torch

from modela_constrained_readout import SharedHeadCorrection, spectral_matrices
from modela_joint_readout import set_linear_precision


@torch.no_grad()
def correct_last_mlp(model, optimizer, make_records, physics, interface, scale, gate, controls):
    if getattr(model,"modela_mesh_levels",1)>=2:
        from modela_multilevel import multilevel_joint_step
        return multilevel_joint_step(model,optimizer,make_records,physics,interface,scale,gate,controls)
    block = model.blocks[-1]
    layer, normalization, head = block.ln_mlp1[1].layers[-1], block.ln_mlp2[0], block.ln_mlp2[-1]
    rows = make_records()
    if not rows or not all(row.joint for row in rows):
        return None
    old_mode = getattr(model,"modela_linear_precision","native")
    dtype, original_class = layer.weight.dtype, type(layer)
    head_dtype, head_class = head.weight.dtype, type(head)
    origin = layer.weight.clone(), layer.bias.clone()
    committed = False
    try:
        set_linear_precision(model,"last_hidden_and_head")
        activations, inverse_scales = [], []
        staging = "cpu" if len(rows)>1 else layer.weight.device
        def remember(_, args):
            x = args[0].detach().reshape(-1,args[0].shape[-1]).double()
            inverse_scales.append((x.var(1,unbiased=False,keepdim=True)+normalization.eps).rsqrt().to(staging))
        hooks = [layer.register_forward_pre_hook(lambda _,a: activations.append(a[0].detach().to(staging))),
                 normalization.register_forward_pre_hook(remember)]
        try:
            current = make_records()
        finally:
            for hook in hooks:
                hook.remove()
        matrices = []
        for h,inv in zip(activations,inverse_scales,strict=True):
            h = h.reshape(-1,h.shape[-1]).double()
            matrices.append(torch.cat((h,torch.ones_like(h[:,:1])),1)*inv)
        del activations,inverse_scales
        basis = spectral_matrices(matrices,layer.weight.device)
        del matrices
        readout = head.weight.double()*normalization.weight.double()
        inverse = torch.linalg.pinv(readout-readout.mean(1,keepdim=True))
        correction = SharedHeadCorrection(current,physics,interface,scale,gate,basis)
        previous_value, previously_passed = correction.merit([r.field for r in rows])
        coordinates = SimpleNamespace(weight=basis[1].new_zeros((len(scale),layer.in_features)),
                                      bias=basis[1].new_zeros(len(scale)))
        def rollout():
            layer.weight.copy_(origin[0].double()+inverse@coordinates.weight)
            layer.bias.copy_(origin[1].double()+inverse@coordinates.bias)
            return [r.field for r in make_records()]
        fraction, _ = correction.feasible_step(coordinates,rollout,controls,previous_value)
        if not fraction:
            layer.weight.copy_(origin[0])
            layer.bias.copy_(origin[1])
            fraction, _ = correction.update(coordinates,rollout,controls)
        if not fraction:
            return None
        after, passed = correction.merit(rollout())
        if not after<previous_value or (previously_passed and not passed):
            return None
        delta = (layer.weight-origin[0]).square().sum()+(layer.bias-origin[1]).square().sum()
        for p in (layer.weight,layer.bias):
            optimizer.state.pop(p,None)
        committed = True
        return dict(lr=0.,fraction=fraction,rank=basis[1].shape[1],change=math.sqrt(delta.item()),merit=after)
    finally:
        if not committed:
            layer.__class__ = original_class
            layer.to(dtype=dtype)
            layer.weight.copy_(origin[0])
            layer.bias.copy_(origin[1])
            head.__class__ = head_class
            head.to(dtype=head_dtype)
            model.modela_linear_precision = old_mode

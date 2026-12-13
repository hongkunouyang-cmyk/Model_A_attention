"""由四场数据损失的残差求现有输出层的线性校正，所有候选通过网络重新前向核验。"""
import math
import torch


@torch.no_grad()
def readout_direction(head, samples):
    """在一个共享输出层累计所有位置的正规方程。每条样本保留本位置的监督权重。"""
    width = head.in_features + 1
    channels = head.out_features
    gram = head.weight.new_zeros((channels, width, width), dtype=torch.float64)
    rhs = head.weight.new_zeros((channels, width), dtype=torch.float64)
    for features, residual, shares in samples:
        h = features.reshape(-1, head.in_features).double()
        h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
        gap = residual.reshape(-1, channels).double()
        weights = shares.to(h).reshape(channels)
        gram.add_(weights[:, None, None] * (h.T @ h / len(h)))
        rhs.add_(weights[:, None] * (gap.T @ h / len(h)))
    eigen, axes = torch.linalg.eigh(gram)
    keep = (eigen > eigen[:, -1:] * 5e-7**2) & (eigen > 0.)
    coordinates = (axes.transpose(-2,-1) @ rhs.unsqueeze(-1)).squeeze(-1)
    coordinates = torch.where(keep, coordinates/eigen.clamp_min(1e-300), 0.)
    direction = (axes @ coordinates.unsqueeze(-1)).squeeze(-1)
    if not torch.isfinite(direction).all():
        raise FloatingPointError("数据损失的输出层校正含非有限值")
    return direction


@torch.no_grad()
def single_direction(model, predict, target, scale, shares):
    head = model.blocks[-1].ln_mlp2[-1]
    captured = []
    hook = head.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
    try:
        _, field = predict()
    finally:
        hook.remove()
    features = captured[0]
    residual = (target.double()-field.double()) / scale.double()
    # 单个时步各通道的权重在所有节点上相同。正权重不改变各列最小二乘解。
    if (shares <= 0).any():
        raise ValueError("四个数据通道需要正权重")
    h = features.reshape(-1, head.in_features).double()
    h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
    eigen, axes = torch.linalg.eigh(h.T @ h / len(h))
    keep = eigen > eigen[-1]*5e-7**2
    basis = axes[:, keep]
    rhs = residual.reshape(-1, head.out_features).T @ h / len(h)
    direction = ((rhs @ basis) / eigen[keep]) @ basis.T
    fitted = torch.nn.functional.linear(features.double(), direction[:, :-1], direction[:, -1])
    floor = (residual - fitted).square().mean(dim=(0,1)).sqrt().tolist()
    return direction, floor


@torch.no_grad()
def ridge_coefficients(response,s,v,floor,count,handoff,dtype):
    eps = torch.finfo(dtype).eps
    allowed = torch.maximum(torch.full_like(floor,handoff**2*(1.-64*eps)),
                            floor+math.sqrt(eps)*floor.clamp_min(handoff**2))
    unused = count*(allowed-floor)
    low = torch.zeros_like(floor)
    high = torch.full_like(floor,s[0].square().item()/torch.finfo(s.dtype).eps)
    # Geometric bisection finds the largest ridge regularizer meeting each channel's residual bound.
    for _ in range(56):
        middle = (low.clamp_min(torch.finfo(s.dtype).eps*s[-1].square())*high).sqrt()
        rejected = ((middle[:,None]/(s.square()+middle[:,None])*response).square().sum(1) > unused)
        high = torch.where(rejected,middle,high)
        low = torch.where(rejected,low,middle)
    return ((response*s)/(s.square()+low[:,None]))@v


@torch.no_grad()
def minimum_norm_data_direction(model, predict, target, scale, handoff):
    """从数据残差计算满足交接精度的最小范数末层，消除旧时步多余的权重方向。"""
    head = model.blocks[-1].ln_mlp2[-1]
    inputs = []
    hook = head.register_forward_pre_hook(lambda _,args: inputs.append(args[0].detach()))
    try:
        _, field = predict()
    finally:
        hook.remove()
    x = inputs[0].reshape(-1,head.in_features).double()
    x = torch.cat((x,torch.ones_like(x[:,:1])),dim=1)
    u, s, v = torch.linalg.svd(x,full_matrices=False,driver="gesvd")
    keep = s > s[0]*max(x.shape)*torch.finfo(s.dtype).eps
    u,s,v = u[:,keep],s[keep],v[keep]
    weights = torch.cat((head.weight.double(),head.bias.double()[:,None]),dim=1)
    residual = ((target.double()-field.double())/scale.double()).reshape(len(x),-1)
    projected = (u.T@residual).T
    floor = (residual-u@projected.T).square().mean(0)
    response = projected+(weights@v.T)*s
    fitted = ridge_coefficients(response,s,v,floor,len(x),handoff,field.dtype)
    return fitted-weights, floor.sqrt().tolist()


@torch.no_grad()
def try_data_readout(head, direction, baseline, measure_loss):
    weight, bias = head.weight.detach().clone(), head.bias.detach().clone()
    fraction, accepted = 1., False
    try:
        while fraction >= torch.finfo(torch.float64).eps:
            head.weight.copy_(weight + fraction*direction[:, :-1])
            head.bias.copy_(bias + fraction*direction[:, -1])
            try:
                candidate = float(measure_loss())
            except FloatingPointError:
                candidate = math.inf
            if math.isfinite(candidate) and baseline-candidate > torch.finfo(torch.float32).eps*baseline:
                accepted = True
                return fraction
            if torch.equal(weight, head.weight) and torch.equal(bias, head.bias):
                break
            fraction *= .5
        return 0.
    finally:
        if not accepted:
            head.weight.copy_(weight)
            head.bias.copy_(bias)

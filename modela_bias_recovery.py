"""单步联合训练停滞时，利用原网络末个前馈层的偏置作受约束的阻尼校正。"""
import math

import torch

from modela_constrained_readout import violation_penalty


def _bias_jacobian(model, make_records, scale):
    first = model.blocks[-1].ln_mlp1[1].layers[0]
    saved = []

    def capture(_layer, _inputs, values):
        local = values.detach().requires_grad_(True)
        saved.append(local)
        return local

    hook = first.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            row = make_records()[0]
            derivatives = []
            for k in range(len(scale)):
                # 从这里到输出各节点独立，通道求和后仍保留每个节点自己的导数。
                output = (row.field[..., k] / scale[k]).sum()
                grad, = torch.autograd.grad(output, saved[0], retain_graph=k+1 < len(scale))
                derivatives.append(grad[0].detach().double())
    finally:
        hook.remove()
    return row, first.bias, torch.stack(derivatives)


@torch.no_grad()
def correct_stalled_bias(model, optimizer, make_records, physics, interface, scale, gate, controls):
    row, bias, derivatives = _bias_jacobian(model, make_records, scale)

    def metrics(r):
        mse = ((r.field-r.target) / scale).square().mean((0, 1))
        term = physics(r.field, r.context)
        current = interface.window_loss(r.index, r.field, r.context.previous).item()
        fixed = mse.mean().item() + term.loss.item() + term.boundary_loss.item() + interface.coefficient*current
        excess = violation_penalty(mse, term, physics, gate).item()
        return fixed, current, mse.max().item(), term.metric.item(), term.boundary_metric.item(), excess

    before = metrics(row)
    if before[-1] == 0:
        return None
    residual = ((row.target-row.field) / scale)[0].detach().double()
    failed = residual.square().mean(0) > gate.data_rmse**2
    weights = (1. + 4.*failed.double()).sqrt()
    data_response = (derivatives*weights[:, None, None]).reshape(-1, len(bias))
    data_target = (residual.T*weights[:, None]).reshape(-1)
    units = data_response.square().mean(0).sqrt().clamp_min(torch.finfo(torch.float64).eps)
    data_response /= units
    energy = interface.reference_energy(row.index).sqrt()
    current_target = -interface.signed_vector_residual(row.index, row.field, row.context.previous).reshape(-1)/energy
    local = derivatives[:, interface.nodes, :].permute(3, 1, 2, 0) * scale.double()
    # 数值方向和训练损失共用同一个有限元矢量算子。
    current_response = torch.vmap(interface.vector)(local).flatten(1).T / (energy*units)
    del derivatives, local
    j_grad = current_response.T @ current_target / len(current_target)
    normal = data_response.T @ data_response / len(data_target)
    normal += interface.coefficient * (current_response.T @ current_response) / len(current_target)
    rhs = data_response.T @ data_target / len(data_target) + interface.coefficient*j_grad
    del data_response
    values, vectors = torch.linalg.eigh(normal)
    values.clamp_min_(0)
    if not torch.isfinite(values[-1]).item() or values[-1].item() <= 0:
        return None
    data_axis, current_axis = vectors.T @ rhs, vectors.T @ j_grad
    original = bias.detach().clone()
    committed = False
    best = None
    improvement = torch.finfo(row.field.dtype).eps

    def result(fraction, damping, merit):
        return dict(lr=0., fraction=fraction, change=(bias.double()-original.double()).norm().item(),
                    rank=int((values>damping*values[-1]).sum().item()), merit=merit,
                    bias_updated=True, recovery="signed-current-preserving native bias correction")

    try:
        # 正则化仅改变求解方向，每个真实候选仍用原损失和原阈值评估。
        for damping in dict.fromkeys((1e-3, 1e-5, controls["damping"])):
            spectrum = values + damping*values[-1]
            direction = vectors @ (data_axis/spectrum)
            protect = vectors @ (current_axis/spectrum)
            initial_j = current_response @ direction - current_target
            correction_j = current_response @ protect
            a = correction_j.square().mean().item()
            b = (initial_j*correction_j).mean().item()
            c = initial_j.square().mean().item() - before[1]
            minimum = max(0., -b/a) if a > 0 else 0.
            discriminant = b*b-a*c
            edge = 0.
            if c > 0:
                edge = c/(-b + math.sqrt(discriminant)) if minimum > 0 and discriminant > 0 else minimum
            for multiplier in dict.fromkeys((edge, .5*(edge+minimum), minimum)):
                step = (direction + multiplier*protect)/units
                fraction = controls["relax"]
                while fraction >= math.sqrt(torch.finfo(row.field.dtype).eps):
                    bias.copy_(original.double() + fraction*step)
                    after = metrics(make_records()[0])
                    protects = all(x <= y for x, y in zip(after[1:5], before[1:5]))
                    if protects and before[0]-after[0] > improvement*before[0] and after[-1] < before[-1]*(1.-improvement):
                        if after[-1] == 0:
                            accepted = result(fraction, damping, after[0])
                            optimizer.state.pop(bias, None)
                            committed = True
                            return accepted
                        if best is None or (after[-1], after[0]) < best[0]:
                            best = ((after[-1], after[0]), bias.detach().clone(), fraction, damping)
                    fraction *= .5
        if best is not None:
            (_, merit), weights, fraction, damping = best
            bias.copy_(weights)
            accepted = result(fraction, damping, merit)
            optimizer.state.pop(bias, None)
            committed = True
            return accepted
    finally:
        if not committed:
            bias.copy_(original)
    return None

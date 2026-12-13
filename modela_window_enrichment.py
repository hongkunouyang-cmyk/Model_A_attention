"""保留当前自由递推，在原网络前馈层的剩余神经元上按双窗监督残差增补空间方向。"""
import math

import torch

from modela_adaptive_mesh import _choose_features
from modela_joint_readout import set_linear_precision
from modela_mesh_features import _capture
from modela_physics import StepContext
from modela_recurrent_calibration import protect_conditional, recurrent_precision_state
from modela_train import _predict
from modela_window_feedback import refine_conditioned_pair


@torch.no_grad()
def enrich_pair(problem, optimizer, active, gate, controls, count, observe):
    model = problem.model
    incumbent = getattr(model, "modela_conditional_readout", None)
    if not incumbent or not active or incumbent["size"] >= count:
        return None
    old_count = incumbent["size"]
    blocks = model.blocks[:-1]
    before, traces, _ = problem.evaluate(active)
    baseline = problem.objective_components(before, active).sum().item()
    residual = torch.cat([
        (problem.frames[index].target[0].double() - traces[first,last][index][0].double()) / problem.scale.double()
        for first,last in problem.windows for index in range(first,last+1)
    ], dim=1)
    eig, axes = torch.linalg.eigh(residual.T @ residual)
    residual = residual @ axes[:,eig > eig[-1] * 1e-6]
    del traces

    def passes(row):
        return (row[:4].max().item() <= gate.data_rmse**2 and row[5].item() <= gate.physics_tolerance
                and row[7].item() <= gate.boundary_tolerance)

    protected = [key for key in active if passes(before[key])]
    original_weights = {name: value.detach().cpu().clone() for name,value in model.state_dict().items()}
    old_precision = getattr(model, "modela_linear_precision", "native")
    precision = recurrent_precision_state(model)
    spec = dict(incumbent, size=count, candidate_shape=(count, "enriched", True))
    accepted = False
    try:
        set_linear_precision(model, "mesh_recurrence")
        start = problem.windows[0][0]
        frame = problem.frames[start]
        ctx = StepContext(start, problem.seeds[start-1], frame.forcing, problem.data.coordinates,
                          dt=frame.dt, previous_forcing=problem.forcings[start])

        def predict():
            return _predict(model, ctx, problem.data.normalization, None, problem.physics.project)

        xyz = problem.data.normalization.model_inputs(ctx.previous, ctx.forcing, ctx.embedding)["embedding"][0].double()
        _, hidden = _capture(predict, [block.ln_mlp1[1].layers[-1] for block in blocks])
        current = [h[:,:old_count].contiguous() for h in hidden]
        anchors = [problem.seeds[a-1][0].double() / problem.scale.double() for a,_ in problem.windows]
        history = torch.cat(anchors + current, dim=1)
        del current, hidden
        new_slice = slice(old_count, count)
        for block in blocks:
            norm = block.ln_mlp1[0]
            first, last = block.ln_mlp1[1].layers[0], block.ln_mlp1[1].layers[-1]
            _, (latent, old_hidden) = _capture(predict, (norm, last))
            chosen = _choose_features(latent, history, torch.ones_like(latent[:,:1]), residual, xyz,
                                      count-old_count, norm, retain_from=0, adaptive_centers=True)
            if chosen is None:
                return None
            # 旧的剩余单元仍可能影响其他通道。先将其平均响应并入本层偏置。
            last.bias.add_(last.weight[:,new_slice].double() @ old_hidden[:,new_slice].mean(0))
            last.weight[:,new_slice].zero_()
            first.weight[new_slice].zero_()
            first.weight[new_slice,:11].copy_(chosen)
            first.bias[new_slice].copy_(-(chosen @ norm.bias[:11].double()))
            _, (new_hidden,) = _capture(predict, (last,))
            history = torch.cat((history, new_hidden[:,new_slice]),dim=1)
            del latent, old_hidden, new_hidden, chosen
        del history, residual
        measured = problem.evaluate(active)[0]
        observe(0, "preserved_basis", measured)
        used = 0
        while True:
            previous = problem.objective_components(measured,active).sum().item()
            result = refine_conditioned_pair(problem, optimizer, active, gate, controls, working_spec=spec)
            if result is None:
                observe(used, "discarded", measured)
                return None
            measured = problem.evaluate(active)[0]
            used += 1
            observe(used, "damped_shared", measured)
            actual = problem.objective_components(measured,active).sum().item()
            if (math.isfinite(actual) and baseline-actual > torch.finfo(problem.scale.dtype).eps*baseline
                    and all(passes(measured[key]) for key in protected)):
                break
            if previous-actual <= math.sqrt(torch.finfo(problem.scale.dtype).eps)*previous:
                observe(used, "discarded", measured)
                return None
        optimizer.state.clear()
        model.modela_conditional_readout = spec
        model.modela_geometry_unit_count = count
        protect_conditional(model, optimizer, count, spec["modes"])
        change = math.sqrt(sum((p.detach().cpu().double()-original_weights[key].double()).square().sum().item()
                               for key,p in model.state_dict().items() if p.is_floating_point()))
        observe(used, "selected", measured)
        accepted = True
        return dict(before=baseline, after=actual, size=count, change=change, candidate_updates=used,
                    adaptive_centers=True, drive_basis="retained", enriched_from=old_count)
    finally:
        if not accepted:
            for layer, kind, dtype in precision:
                layer.__class__ = kind
                layer.to(dtype=dtype)
            model.modela_linear_precision = old_precision
            model.load_state_dict(original_weights)

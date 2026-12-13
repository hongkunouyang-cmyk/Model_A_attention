"""用训练段内的连续预测时窗微调已经验收的模型。"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from modela_physics import StepContext
from modela_train import StepNotAccepted, StepProgress, _loss_terms, drive_change, field_metrics


def _read_anchor(folder, index, data):
    cached = data.prediction_cache.get(Path(folder).resolve(), {}).get(index)
    if cached is not None:
        return cached
    path = Path(folder) / f"train_{index:05d}.mat"
    mat = loadmat(path, variable_names=["prediction", "global_node_ids", "step_index", "time_s"])
    values = mat["prediction"]
    if (mat["step_index"].item() != index or mat["time_s"].item() != data.input_time(index)
            or not np.array_equal(mat["global_node_ids"].ravel(), data.global_ids)
            or values.shape != (len(data.global_ids), 4) or not np.isfinite(values).all()):
        raise ValueError(f"{path} 的历史预测与本次训练的时步或节点不匹配")
    return data.cache_prediction(folder, index, data.coordinates.new_tensor(values).unsqueeze(0))


def fit_increment_amplitudes(data, folder, end, length, *, supervised=False):
    """以训练预测拟合各分量增量的空间 RMS 与已知激励变化的局部线性关系。"""
    start = end - length + 1
    if start < 1 or length < 4:
        raise ValueError("拟合增量幅值至少需要四份连续训练预测")
    drive, _ = data.read_input(start)
    field = _read_anchor(folder, start, data)
    scale = data.normalization.field_reference(field)
    targets = {s.index: s.target for s in data.training_steps(range(start, end + 1))} if supervised else {}
    changes, amplitudes = [], []
    for index in range(start + 1, end + 1):
        next_drive, _ = data.read_input(index)
        next_field = _read_anchor(folder, index, data)
        changes.append(drive_change(next_drive, drive).item())
        increment = (next_field - field) / scale
        magnitude = increment.square().mean(dim=(0, 1)).sqrt()
        if supervised:
            # 对每个节点最小化 a * 预测方向 - 训练标签增量，正规方程的右端等于投影均值。
            direction = increment / magnitude.clamp_min(1e-8)
            target_change = (targets[index] - targets[index - 1]) / scale
            magnitude = (direction * target_change).mean(dim=(0, 1))
        amplitudes.append(magnitude.tolist())
        drive, field = next_drive, next_field
    reference = changes[-1]
    centered = (np.asarray(changes) - reference) / data.normalization.forcing_scale
    design = np.column_stack((np.ones_like(centered), centered))
    coefficients, _, rank, _ = np.linalg.lstsq(design, amplitudes, rcond=None)
    if rank < 2 or not np.isfinite(coefficients).all() or (coefficients[0] <= 0).any():
        raise ValueError("训练预测无法提供有效的增量幅值标定")
    return dict(reference=reference, intercept=coefficients[0].tolist(),
                slope=(coefficients[1] / data.normalization.forcing_scale).tolist(),
                fit_kind="training_increment_least_squares" if supervised else "training_prediction_amplitudes")


def _window(model, data, physics, frames, first, length, seed, seed_forcing, gate, channel_weights, truncate, *,
            training, gradient_fraction=1.0, increment_weight=0., seed_target=None, end_data_weight=1.,
            window_losses=None):
    """每步用模型前一步预测，所有真值仅用于该步数据 MSE。"""
    previous = seed
    previous_forcing = seed_forcing
    previous_target = seed_target
    scaled = None
    raw_rows = []
    increment_rows = []
    predictions = {}
    chunk = []
    scale = data.normalization.field_reference(seed)
    with torch.set_grad_enabled(training):
        for offset, index in enumerate(range(first, first + length), 1):
            step = frames[index]
            ctx = StepContext(
                index, previous, step.forcing, data.coordinates, dt=step.dt, previous_forcing=previous_forcing,
            )
            scaled, prediction, mse, term = _loss_terms(
                model, ctx, data.normalization, scaled, step.target, slice(None), scale, physics,
            )
            group_values = torch.stack(tuple(term.components.values())).detach()
            raw_rows.append(torch.cat((mse.detach(), torch.stack((
                term.loss.detach(), term.metric.detach(), term.boundary_loss.detach(),
                term.boundary_metric.detach())), group_values)))
            if increment_weight:
                error_change = ((prediction - previous) - (step.target - previous_target)) / scale
                increment_mse = error_change.square().mean(dim=(0, 1))
                increment_rows.append(increment_mse.detach())
                previous_target = step.target
            if training:
                data_weight = end_data_weight if offset == length else 1.
                objective = data_weight * (mse * channel_weights).mean() + gate.physics_weight * term.loss
                objective = objective + gate.boundary_weight * term.boundary_loss
                if increment_weight:
                    objective = objective + increment_weight * (increment_mse * channel_weights).mean()
                chunk.append(objective)
                if offset % truncate == 0 or offset == length:
                    (torch.stack(chunk).sum() * (gradient_fraction / length)).backward()
                    chunk.clear()
                    scaled, prediction = scaled.detach(), prediction.detach()
            else:
                predictions[index] = prediction
            previous = prediction
            previous_forcing = step.forcing
    raw = torch.stack(raw_rows)
    averages = raw.mean(dim=0).tolist()
    worst = raw.amax(dim=0)
    report = StepProgress(
        index=first + length - 1, updates=0, status="training", stage="rollout",
        total_loss=sum(averages[:4]) / 4 + averages[4] + averages[6],
        data_loss=sum(averages[:4]) / 4, data_rmse=tuple(worst[:4].sqrt().tolist()),
        physics_loss=averages[4], physics_metric=worst[5].item(),
        boundary_loss=averages[6], boundary_metric=worst[7].item(),
        physics_weight=gate.physics_weight, boundary_weight=gate.boundary_weight,
        components=dict(zip(term.components, averages[8:], strict=True)),
        **field_metrics(prediction, step.target),
    )
    if window_losses is not None:
        window_losses[(first, first + length - 1)] = (report, averages[:4])
    increment_rmse = None
    if increment_rows:
        increment_rmse = tuple(torch.stack(increment_rows).mean(dim=0).sqrt().tolist())
    return report, predictions, increment_rmse


def _mean_report(reports):
    if len(reports) == 1:
        return reports[0]
    data, physics, boundary = np.mean(
        [(r.data_loss, r.physics_loss, r.boundary_loss) for r in reports], axis=0
    ).tolist()
    return replace(
        reports[0], total_loss=data + physics + boundary,
        data_loss=data, physics_loss=physics, boundary_loss=boundary,
        data_rmse=tuple(map(max, zip(*(r.data_rmse for r in reports), strict=True))),
        physics_metric=max(r.physics_metric for r in reports),
        boundary_metric=max(r.boundary_metric for r in reports),
        components={name: sum(r.components[name] for r in reports) / len(reports)
                    for name in reports[0].components},
    )


def refine_rollout(model, optimizer, data, physics, gate, args, logger, save_candidate):
    """共享权重预测训练段的多个时间窗，截断反传以限制显存。"""
    end = args.train_steps
    length = args.rollout_length
    last_anchor = end - length
    earliest = args.rollout_start if args.rollout_start is not None else max(1, end - 45)
    if not 1 <= earliest <= last_anchor < end or not 1 <= args.rollout_truncate <= length:
        raise ValueError("滚动训练需要位于训练段内的有效起止时步和截断长度")
    anchors = list(range(last_anchor, earliest - 1, -args.rollout_anchor_stride))
    if anchors[-1] != earliest:
        anchors.append(earliest)
    windows = [(anchor + 1, anchor + length) for anchor in anchors]
    seeds = {i: _read_anchor(args.rollout_anchors, i, data) for i in anchors}
    frames = {s.index: s for s in data.training_steps(range(earliest, end + 1))}
    seed_forcing = {i: frames[i].forcing for i in anchors}
    seed_targets = {i: frames[i].target for i in anchors} if args.rollout_increment_weight else {}
    channel_weights = data.coordinates.new_tensor([
        args.rollout_ax_weight, 1., args.rollout_az_weight, args.rollout_phi_weight,
    ])
    channel_weights /= channel_weights.mean()
    # 选模仅使用训练段内两个固定时窗。末窗通过后其预测作为冻结验证的初态。
    probes = list(dict.fromkeys([last_anchor, anchors[len(anchors) // 2]]))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=6)
    best = None
    best_score = float("inf")
    stable = 0
    score_kind = "increment_rmse" if args.rollout_increment_weight else "data_rmse"
    if args.rollout_end_data_weight != 1.:
        score_kind = "end_data_and_increment_rmse"
    logger.event("rollout_started", anchors=anchors, probe_anchors=probes, length=length,
                 truncate=args.rollout_truncate, channel_weights=channel_weights.tolist(),
                 full_batch=args.rollout_full_batch, increment_weight=args.rollout_increment_weight,
                 end_data_weight=args.rollout_end_data_weight)

    for updates in range(args.rollout_updates + 1):
        if updates % 25 == 0 or updates == args.rollout_updates:
            model.eval()
            checks = []
            trends = []
            window_losses = {} if len(windows) == 2 else None
            for anchor in probes:
                report, predictions, trend = _window(
                    model, data, physics, frames, anchor + 1, length, seeds[anchor], seed_forcing[anchor], gate,
                    channel_weights, args.rollout_truncate, training=False,
                    increment_weight=args.rollout_increment_weight, seed_target=seed_targets.get(anchor),
                    window_losses=window_losses,
                )
                checks.append(report)
                if trend is not None:
                    trends.append(max(trend))
                if anchor == last_anchor:
                    terminal = report
                    trace = predictions
            if window_losses is not None:
                logger.window_losses(windows, updates, "check", window_losses)
            worst_data = max(max(report.data_rmse) for report in checks)
            worst_increment = max(trends) if trends else None
            score = worst_data if worst_increment is None else worst_increment
            if args.rollout_end_data_weight != 1.:
                end_rmse = max(value / scale for value, scale in
                               zip(terminal.physical_rmse, data.normalization.field_scale, strict=True))
                score = end_rmse + length * (worst_increment or 0.)
            checked = checks if args.rollout_increment_weight else (terminal,)
            qualifies = all(
                max(r.data_rmse) <= gate.data_rmse and r.physics_metric <= gate.physics_tolerance
                and r.boundary_metric <= gate.boundary_tolerance for r in checked
            )
            logger.event("rollout_check", updates=updates, worst_data_rmse=worst_data,
                         terminal_data_rmse=terminal.data_rmse, terminal_pde_rmse=terminal.physics_metric,
                         terminal_boundary_rmse=terminal.boundary_metric, accepted=qualifies,
                         worst_increment_rmse=worst_increment,
                         selection_score=score,
                         lr=optimizer.param_groups[0]["lr"])
            print(f"rollout check updates={updates} worst_train_RMSE={worst_data:.6g} "
                  f"terminal_RMSE={terminal.data_rmse} increment_RMSE={worst_increment} accepted={qualifies} "
                  f"lr={optimizer.param_groups[0]['lr']:.3g}", flush=True)
            if qualifies and score < best_score:
                best_score = score
                best = (deepcopy(model.state_dict()), deepcopy(optimizer.state_dict()), trace, terminal,
                        updates, worst_data)
                save_candidate(trace[end], updates, True)
            stable = stable + 1 if qualifies and worst_data <= .75 * gate.data_rmse else 0
            if (stable >= 2 and updates >= args.rollout_min_updates) or updates == args.rollout_updates:
                break
            scheduler.step(score)

        window_anchors = anchors if args.rollout_full_batch else [anchors[updates % len(anchors)]]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        reports = []
        window_losses = {} if len(windows) == 2 else None
        for anchor in window_anchors:
            report, _, _ = _window(
                model, data, physics, frames, anchor + 1, length, seeds[anchor], seed_forcing[anchor], gate,
                channel_weights, args.rollout_truncate, training=True,
                gradient_fraction=1. / len(window_anchors),
                increment_weight=args.rollout_increment_weight, seed_target=seed_targets.get(anchor),
                end_data_weight=args.rollout_end_data_weight,
                window_losses=window_losses,
            )
            reports.append(report)
        if window_losses is not None:
            logger.window_losses(windows, updates, "train", window_losses)
        report = _mean_report(reports)
        logger.progress(replace(report, index=end, updates=updates))
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
        optimizer.step()

    if best is None:
        save_candidate(trace[end], updates, False)
        logger.progress(replace(terminal, updates=updates, status="limit_reached"))
        raise StepNotAccepted(f"训练段末尾的 {length} 步滚动仍未达标，RMSE={terminal.data_rmse}")
    weights, opt_state, trace, terminal, best_update, best_data = best
    model.load_state_dict(weights)
    optimizer.load_state_dict(opt_state)
    logger.progress(replace(terminal, updates=updates, status="accepted"))
    logger.event("rollout_selected", updates=best_update, last_optimization_update=updates,
                 score_kind=score_kind,
                 selection_score=best_score, worst_train_data_rmse=best_data, terminal_data_rmse=terminal.data_rmse)
    return trace, best_update

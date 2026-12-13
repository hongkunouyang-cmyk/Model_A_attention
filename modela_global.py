"""训练并联合验收两个滚动窗口。"""

from contextlib import closing
from dataclasses import asdict, replace
import hashlib
import math
from pathlib import Path

import torch

from modela_outputs import RunLog, export_prediction
from modela_refine import _read_anchor, _window, _mean_report
from modela_train import CONSTRAINT_SCHEDULE_VERSION, ConstraintSchedule, StepNotAccepted


def window_pairs(end, *, tail_only=False):
    """末组从第 end-24 步开始，两个 15 步窗口重叠 5 步。"""
    if end < 25:
        raise ValueError("两个 15 步窗口至少需要 25 个训练时步")
    if tail_only:
        return [((end - 24, end - 10), (end - 14, end))]
    if (end - 25) % 10:
        raise ValueError("全段双窗口训练截止步须为 25 + 10*k，标准配置为 185")
    return [((first, first + 14), (first + 10, first + 24))
            for first in range(1, end - 23, 10)]


def fit_window_pair(model, optimizer, data, frames, seeds, previous_forcings, physics,
                    gate, windows, logger, *, truncate, max_updates, save_check=None,
                    schedule=None, updates=0, pair_index=1, pair_count=1):
    """两条轨迹分别自由滚动，每次累加两窗梯度，再更新一次参数。"""
    if not 1 <= truncate <= 15 or not 0 <= updates <= max_updates:
        raise ValueError("双窗口的截断长度或恢复时的更新次数无效")
    schedule = schedule if schedule is not None else ConstraintSchedule()
    weights = data.coordinates.new_ones(len(data.normalization.field_scale))
    logger.event("pair_started", pair=pair_index, windows=windows, updates=updates)

    while True:
        current_gate = replace(gate, physics_weight=schedule.weights(gate)[0],
                               boundary_weight=schedule.weights(gate)[1])
        if updates % gate.weight_update_every == 0 or updates == max_updates:
            model.eval()
            losses, reports, traces = {}, [], {}
            for start, stop in windows:
                report, trace, _ = _window(
                    model, data, physics, frames, start, stop - start + 1,
                    seeds[start - 1], previous_forcings[start], current_gate, weights, truncate,
                    training=False, window_losses=losses,
                )
                reports.append(report)
                traces[(start, stop)] = trace
            terminal = reports[-1]
            report = replace(_mean_report(reports), index=terminal.index,
                             physical_rmse=terminal.physical_rmse, relative_l2=terminal.relative_l2,
                             max_abs_error=terminal.max_abs_error)
            next_schedule = replace(schedule)
            accepted = next_schedule.assess(updates, max(report.data_rmse), report.physics_metric,
                                            report.boundary_metric, gate)
            exhausted = updates == max_updates
            status = "accepted" if accepted else "limit_reached" if exhausted else "training"
            logger.window_losses(windows, updates, "check", losses, gate=gate)
            logger.progress(replace(report, updates=updates, stage=schedule.stage, status=status))
            logger.event("pair_check", pair=pair_index, windows=windows, updates=updates, accepted=accepted,
                         data_ok=max(report.data_rmse) <= gate.data_rmse,
                         pde_ok=report.physics_metric <= gate.physics_tolerance,
                         boundary_ok=report.boundary_metric <= gate.boundary_tolerance,
                         next_weights=next_schedule.weights(gate))
            if updates % logger.log_every == 0 or accepted or exhausted:
                print(f"pair={pair_index}/{pair_count} windows={windows} updates={updates} "
                      f"raw_total={report.total_loss:.6g} data_RMSE={max(report.data_rmse):.6g} "
                      f"pde_RMSE={report.physics_metric:.6g} boundary_RMSE={report.boundary_metric:.6g} "
                      f"lambda_pde={current_gate.physics_weight:.4g} "
                      f"lambda_bc={current_gate.boundary_weight:.4g}", flush=True)
            if save_check is not None:
                save_check(updates, schedule, traces if accepted else None)
            if accepted:
                stem = "loss_" + "_".join(f"{start}-{stop}" for start, stop in windows)
                if stem in logger.window_curves:
                    logger.plot_window_losses(stem)
                    logger.window_curves.pop(stem)
                logger.event("pair_accepted", pair=pair_index, windows=windows, updates=updates,
                             data_rmse=report.data_rmse, pde_rmse=report.physics_metric,
                             boundary_rmse=report.boundary_metric)
                return traces, updates
            del traces, trace
            if exhausted:
                raise StepNotAccepted(f"双窗口 {windows} 已更新 {updates} 次，仍未通过所有未加权 RMSE 验收")
            schedule = next_schedule
            current_gate = replace(gate, physics_weight=schedule.weights(gate)[0],
                                   boundary_weight=schedule.weights(gate)[1])

        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = {}
        for start, stop in windows:
            _window(model, data, physics, frames, start, stop - start + 1,
                    seeds[start - 1], previous_forcings[start], current_gate, weights, truncate,
                    training=True, gradient_fraction=.5, window_losses=losses)
        logger.window_losses(windows, updates, "train", losses, gate=gate)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        updates += 1


def refine_all_steps(model, optimizer, data, physics, gate, args, folder, save_candidate, *, interface=None):
    """从第一阶段保存的预测取窗口初值，保存可续训的调权状态。"""
    tail_only = not getattr(args, "all_window_pairs", False)
    pairs = window_pairs(args.train_steps, tail_only=tail_only)
    if not 1 <= args.global_rollout_truncate <= 15:
        raise ValueError("窗口反传截断长度须在 1 到 15 之间")
    if not 0 < args.global_rollout_updates <= gate.max_updates:
        raise ValueError("每组双窗口的更新上限须在 1 到 max_updates 之间")
    if not math.isfinite(args.global_rollout_lr) or args.global_rollout_lr <= 0:
        raise ValueError("双窗口学习率须为有限正数")
    if gate.weight_update_every is None:
        raise ValueError("双窗口训练需要调权检查间隔")
    if physics.boundary_mode != "soft":
        raise ValueError("本双窗口流程要求通过 soft 边界残差验收")

    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else {}
    cursor = saved.get("pair_cursor")
    options = dict(pairs=pairs, truncate=args.global_rollout_truncate, lr=args.global_rollout_lr,
                   constraint_schedule_version=CONSTRAINT_SCHEDULE_VERSION,
                   acceptance={k: v for k, v in asdict(gate).items() if k != "max_updates"})
    if interface is not None:
        options["step_strategy"] = dict(training_objective="field_pde_boundary_signed_J_per_step",
            operator_sha256=interface.metadata["operator_sha256"], coefficient=interface.coefficient,
            activate_rmse=interface.activate_rmse, rates=(args.lr, args.step1_boundary_lr),
            controls=interface.joint_controls, acceptance_mode="original_consecutive_checks",
            data_optimizer_policy="gate_balanced_guarded_adam_readout_v3", joint_recovery="actual_shared_svd_and_profiled_backbone")
        if getattr(interface,"joint_feasibility_at_handoff",False):
            options["step_strategy"]["joint_feasibility_at_handoff"] = True
    if cursor is not None:
        if cursor["options"] != options:
            raise ValueError("双窗口续训的时窗、学习率、截断长度和验收配置须与检查点一致")
        if cursor["pair_index"] == len(pairs):
            field = saved["field"].to(data.coordinates)
            return field, field / data.normalization.field_reference(field), saved["updates"]
    anchors_folder = getattr(args, "pair_rollout_anchors", None)
    if anchors_folder is None:
        anchors_folder = (Path(cursor["anchors_folder"]) if cursor is not None else
                          Path(folder) / "predictions")
    anchors_folder = Path(anchors_folder).resolve()
    indices = sorted({first - 1 for pair in pairs for first, _ in pair} | {args.train_steps})
    seeds = {0: data.zero_initial()}
    hashes = {}
    for index in indices:
        if index == 0:
            continue
        seeds[index] = _read_anchor(anchors_folder, index, data).detach()
        path = anchors_folder / f"train_{index:05d}.mat"
        hashes[index] = hashlib.sha256(path.read_bytes()).hexdigest()
    if cursor is not None and cursor["anchor_hashes"] != hashes:
        raise ValueError("双窗口续训的已验收历史预测文件发生了变化")
    baseline_end = seeds[args.train_steps]
    start_pair = cursor["pair_index"] if cursor is not None else 0
    if not 0 <= start_pair < len(pairs):
        raise ValueError("双窗口续训的组号超出范围")
    if cursor is None:
        optimizer.state.clear()
    for group in optimizer.param_groups:
        group["lr"] = args.global_rollout_lr
    logger = RunLog(Path(folder) / "window_pairs", args.log_every)
    logger.event("started", pairs=pairs, anchor_source=str(anchors_folder),
                 per_pair_max_updates=args.global_rollout_updates,
                 truncate=args.global_rollout_truncate, start_pair=start_pair + 1,
                 weight_update_every=gate.weight_update_every)
    try:
        for pair_index in range(start_pair, len(pairs)):
            windows = pairs[pair_index]
            first, last = windows[0][0], windows[1][1]
            if tail_only:
                with closing(data.prefetch_pairs(max(1, first - 1), last, dt=physics.dt)) as ready:
                    frames = {s.index: s for s in data.training_steps(ready) if s.index >= first}
            else:
                data.preload(range(first, last + 1))
                frames = {s.index: s for s in data.training_steps(range(first, last + 1))}
            forcings = {start: (torch.zeros_like(frames[start].forcing) if start == 1
                                else data.read_input(start - 1)[0]) for start, _ in windows}
            schedule = (ConstraintSchedule(**cursor["schedule"])
                        if cursor is not None and pair_index == start_pair else ConstraintSchedule())
            updates = cursor["updates"] if cursor is not None and pair_index == start_pair else 0

            def save_check(used, current, traces, strategy=None):
                accepted = traces is not None
                complete = accepted and pair_index == len(pairs) - 1
                if accepted:
                    pair_folder = logger.folder / f"pair_{pair_index + 1:02d}_{first}-{last}"
                    for (start, stop), trace in traces.items():
                        destination = pair_folder / f"window_{start}-{stop}" / "predictions"
                        for index, prediction in trace.items():
                            cached = data.cache_prediction(destination, index, prediction)
                            export_prediction(destination / f"train_{index:05d}.mat", index,
                                              data.input_time(index), data.global_ids, cached)
                snapshot = dict(pair_index=pair_index + int(accepted), updates=0 if accepted else used,
                                accepted_pair=pair_index + 1 if accepted else None,
                                schedule=asdict(ConstraintSchedule() if accepted else current),
                                anchors_folder=str(anchors_folder), anchor_hashes=hashes, options=options,
                                strategy=strategy)
                terminal = traces[windows[-1]][last] if complete else baseline_end
                save_candidate(terminal, used, complete, snapshot)

            pair_solver = fit_window_pair
            extra = {}
            if interface is not None:
                from modela_window_strategy import fit_transferred_pair
                pair_solver = fit_transferred_pair
                extra = dict(interface=interface, rates=(args.lr, args.step1_boundary_lr),
                             strategy_state=cursor.get('strategy') if cursor and pair_index == start_pair else None)
            traces, updates = pair_solver(
                model, optimizer, data, frames, seeds, forcings, physics, gate, windows, logger,
                truncate=args.global_rollout_truncate, max_updates=args.global_rollout_updates,
                schedule=schedule, updates=updates, save_check=save_check,
                pair_index=pair_index + 1, pair_count=len(pairs), **extra,
            )
        terminal = traces[pairs[-1][-1]][args.train_steps]
        return terminal, terminal / data.normalization.field_reference(terminal), updates
    finally:
        logger.close()


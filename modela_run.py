"""真实导体数据入口，默认 1–185 步训练，186–200 步冻结权重滚动测试。"""

import argparse
from dataclasses import asdict
from datetime import datetime
from itertools import islice
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
import torch

from modela_backbone import build_transolver
from modela_generate_data import ConductorNormalization, SplitData
from modela_outputs import RunLog, atomic_checkpoint, export_prediction
from modela_physics import ConductorPointConstraints, StepContext
from modela_refine import fit_increment_amplitudes, refine_rollout, _read_anchor
from modela_global import refine_all_steps, window_pairs
from modela_train import (
    CONSTRAINT_SCHEDULE_VERSION, Acceptance, ConstraintSchedule, TrainingCursor, drive_change,
    field_metrics, fit_dataset, rollout_steps,
)


def run(args):
    first_only = getattr(args, "step1_only", False)
    transfer = (getattr(args, "all_step_strategy", False) or
                (not first_only and getattr(args, "step1_joint_config", None) is not None))
    args.all_step_strategy = transfer
    if transfer:
        args.fem_source = args.source
        if args.rollout_updates or args.rollout_supervised_rate_fit:
            raise ValueError("全流程策略使用单步训练、双窗口和冻结测试")
    if first_only:
        if args.test_only or args.rollout_updates or args.global_rollout_updates or args.all_window_pairs:
            raise ValueError("仅训练第 1 步与滚动训练或冻结测试不能同时启用")
        args.train_steps = args.total_steps = 1
    elif not (0 < args.train_steps < args.total_steps <= 200):
        raise ValueError("需要 0 < train_steps < total_steps <= 200")
    if args.log_every < 1 or args.max_updates < 1 or args.lr <= 0:
        raise ValueError("日志间隔、更新上限、学习率必须为正数")
    constraint_lr = getattr(args, "step1_boundary_lr", None)
    if constraint_lr is not None and (constraint_lr <= 0 or not math.isfinite(constraint_lr)):
        raise ValueError("第 1 时步开启边界后的学习率必须为有限正数")
    first_step_rates = (args.lr, constraint_lr) if constraint_lr is not None else None
    interface_path = getattr(args, "step1_interface_operator", None)
    interface_weight = getattr(args, "step1_interface_weight", None)
    refine_at = getattr(args, "step1_readout_refine_at", None)
    joint_path = getattr(args, "step1_joint_config", None)
    joint_controls = None
    if joint_path is not None:
        from modela_joint_readout import read_controls
        joint_controls = read_controls(joint_path)
        if transfer:
            joint_controls = {key: joint_controls[key] for key in ("damping", "relax", "edge_weight", "common")}
        if (not (first_only or transfer) or interface_path is None or refine_at is not None or
                not str(args.device).startswith("cuda") or args.boundary_mode == "hard" or
                args.physics_weight != 1. or args.boundary_weight != 1. or
                (not transfer and joint_controls["minimum_updates"] > args.max_updates)):
            raise ValueError("联合读出需要 CUDA、软边界、完整物理权重及相应的训练配置")
    if refine_at is not None and (interface_path is None or not 0 < refine_at < args.max_updates):
        raise ValueError("末层精修需要启用界面拟合，起点须在本时步更新预算内")
    if (interface_path is None) != (interface_weight is None):
        raise ValueError("需同时指定首步界面算子与监督系数")
    if interface_path is not None and (not (first_only or transfer) or first_step_rates is None or
            not math.isfinite(interface_weight) or interface_weight <= 0):
        raise ValueError("界面试验需要仅运行首步、分阶段学习率和正的界面监督系数")
    if transfer and (joint_controls is None or first_step_rates is None or interface_path is None):
        raise ValueError("完整训练需要原首步的分阶段学习率、界面算子、监督权重及阻尼配置")
    global_updates = getattr(args, "global_rollout_updates", None)
    if global_updates is None:
        global_updates = (0 if args.test_only or args.rollout_updates or args.train_steps < 25
                          else min(20000, args.max_updates))
    args.global_rollout_updates = global_updates
    if args.global_rollout_truncate is None:
        args.global_rollout_truncate = 15 if args.all_window_pairs else 2
    if not 0 <= global_updates <= args.max_updates:
        raise ValueError("每组双窗口更新上限须在 0 到 max_updates 之间")
    if global_updates and (args.test_only or args.rollout_updates
                           or not 1 <= args.global_rollout_truncate <= 15
                           or not math.isfinite(args.global_rollout_lr) or args.global_rollout_lr <= 0):
        raise ValueError("双窗口流程需要独立的训练模式、1–15 的截断长度和正的学习率")
    if global_updates:
        window_pairs(args.train_steps, tail_only=not args.all_window_pairs)
    if args.rollout_updates < 0 or args.rollout_updates > args.max_updates:
        raise ValueError("滚动微调轮数须在 0 和更新上限之间")
    if not 0 <= args.rollout_min_updates <= args.rollout_updates:
        raise ValueError("滚动微调最少更新次数须在 0 和本次微调上限之间")
    if args.rollout_updates and (
        args.resume is None or args.test_only or args.rollout_anchors is None
        or not all(math.isfinite(x) and x > 0 for x in (
            args.rollout_lr, args.rollout_ax_weight, args.rollout_az_weight, args.rollout_phi_weight,
            args.rollout_end_data_weight,
        ))
    ):
        raise ValueError("滚动微调需要已验收的检查点、训练段历史预测和正的学习率及电势权重")
    if args.rollout_increment_scale is not None and (
        not args.rollout_updates or not math.isfinite(args.rollout_increment_scale)
        or args.rollout_increment_scale <= 0
    ):
        raise ValueError("指定增量尺度需要启用滚动微调，并使用有限正值")
    if args.rollout_drive_change_weight is not None and (
        not args.rollout_updates or not math.isfinite(args.rollout_drive_change_weight)
        or args.rollout_drive_change_weight <= 0
    ):
        raise ValueError("指定激励增量权重需要启用滚动微调，并使用有限正值")
    if (args.rollout_anchor_stride < 1 or not math.isfinite(args.rollout_increment_weight)
            or args.rollout_increment_weight < 0):
        raise ValueError("滚动时窗间隔须为正数，增量数据项权重须为有限非负数")
    if args.rollout_rate_fit_source is not None and not args.rollout_updates:
        raise ValueError("使用训练预测标定增量幅值需要启用滚动微调")
    if args.rollout_supervised_rate_fit and args.rollout_rate_fit_source is None:
        raise ValueError("以训练增量残差标定幅值需要指定训练预测目录")
    gate = Acceptance(args.tolerance, args.max_updates, args.physics_tolerance, args.physics_weight,
                      args.boundary_tolerance, args.boundary_weight, args.weight_update_every)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU，请检查 oliverpytorch 环境")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    model_args = dict(state_dim=4, forcing_dim=1, embedding_dim=3,
                      n_layers=args.layers, n_hidden=args.hidden, n_head=args.heads,
                      slice_num=args.slices, time_input=False)
    data = SplitData(args.source / "modela_split_data", dtype=dtype, device=device)
    norm = ConductorNormalization.from_coordinates(data.coordinates, field_scale=tuple(args.field_scales),
                                                    forcing_scale=args.forcing_scale)
    data.normalization = norm
    dt = data.input_time(1)
    if dt <= 0:
        raise ValueError("本入口要求固定且为正的时间步长")
    rule = ConductorPointConstraints(args.source, norm.field_scale, dtype=dtype,
                                     fem_folder=args.fem_source, dt=dt,
                                     forcing_scale=norm.forcing_scale).to(device)
    boundary_mode = getattr(args, "boundary_mode", "soft")
    if boundary_mode == "auto":
        boundary_mode = "soft"
        if args.resume:
            boundary_mode = torch.load(args.resume, map_location="cpu", weights_only=True).get("boundary_mode", "hard")
    rule.boundary_mode = boundary_mode
    if not np.array_equal(data.global_ids, rule.global_ids.cpu().numpy()):
        raise ValueError("网络节点与物理算子的节点编号不一致")
    rule.prepare_device(args.source / "modela_cache")
    interface = None
    if transfer:
        from modela_transient_interface import TransientInterfaceCurrent
        if boundary_mode != "soft":
            raise ValueError("全流程阻尼读出需要软边界")
        interface = TransientInterfaceCurrent(interface_path, data, dt, interface_weight, .0025, joint_controls)
        interface.transfer = True
        handoff_option = getattr(args, "joint_feasibility_at_handoff", None)
        interface.joint_feasibility_at_handoff = handoff_option is not False
        interface.active_frame = None
    elif interface_path is not None:
        from modela_interface import Step1InterfaceCurrent
        if boundary_mode != "soft":
            raise ValueError("首步界面试验需要软边界")
        interface = Step1InterfaceCurrent(interface_path, data, dt, interface_weight, activate_rmse=.0025)
        interface.refine_at = refine_at
        if joint_controls is not None:
            interface.configure_joint(data, joint_controls)
    model = build_transolver(**model_args).to(device=device, dtype=dtype)
    initial_weights = getattr(args, "initialize_weights", None)
    if initial_weights is not None:
        if args.resume:
            raise ValueError("initialize-weights 与 resume 只能选择一个")
        initial_state = torch.load(initial_weights, map_location=device, weights_only=True)
        if (initial_state["model_args"] != model_args or initial_state["normalization"] != asdict(norm)
                or not np.array_equal(initial_state["global_node_ids"], data.global_ids)
                or not np.isclose(initial_state["dt"], dt, rtol=1e-8, atol=0)):
            raise ValueError("初始化权重的主干与归一化须一致")
        if initial_state.get("rate_fit") is not None or initial_state.get("increment_scale") is not None:
            raise ValueError("初始化需要绝对场输出的基线权重")
        if initial_state.get("linear_precision", "native") != "native":
            from modela_joint_readout import set_linear_precision
            set_linear_precision(model, initial_state["linear_precision"])
        model.load_state_dict(initial_state["model"])
        del initial_state
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, capturable=device.type == "cuda")
    previous = data.zero_initial()
    normalized = None
    accepted_index = 0
    accepted_updates = 0
    cursor = TrainingCursor()
    increment_scale = None
    drive_feature = None
    rate_fit = None
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if transfer and handoff_option is None:
            saved_handoff = state.get("joint_feasibility_at_handoff")
            if saved_handoff is None and Path(args.resume).parent.name == "train":
                parent_config = Path(args.resume).parent.parent / "config.json"
                if parent_config.is_file():
                    prior = json.loads(parent_config.read_text(encoding="utf-8-sig"))
                    saved_handoff = prior.get("joint_feasibility_at_handoff")
            if saved_handoff is not None:
                interface.joint_feasibility_at_handoff = bool(saved_handoff)
        if first_step_rates is None and state.get("first_step_learning_rates") is not None:
            first_step_rates = tuple(state["first_step_learning_rates"])
        if state.get("boundary_mode", "hard") != boundary_mode:
            raise ValueError("续训的边界模式须与检查点一致，重新训练请使用 initialize-weights")
        if state.get("status") == "rollout_unaccepted" and not args.rollout_updates:
            raise ValueError("滚动微调未验收的检查点须继续微调")
        if state.get("status") == "global_unaccepted":
            raise ValueError("旧整段滚动未验收，请从第一阶段已验收的 step185 检查点进入双窗口流程")
        if state.get("status") == "pair_pending" and not global_updates:
            raise ValueError("双窗口尚未全部验收，须继续双窗口训练")
        if (state["model_args"] != model_args or state["normalization"] != asdict(norm)
                or not np.array_equal(np.asarray(state["global_node_ids"]), data.global_ids)):
            raise ValueError("检查点的主干、归一化或节点编号与当前配置不一致")
        if state.get("linear_precision", "native") != "native":
            from modela_joint_readout import set_linear_precision
            set_linear_precision(model, state["linear_precision"])
        model.load_state_dict(state["model"])
        model.modela_mesh_conditioned = bool(state.get("mesh_conditioned",False))
        model.modela_mesh_stabilized = bool(state.get("mesh_stabilized",False))
        model.modela_spatial_increment=bool(state.get("spatial_increment",False))
        model.modela_conditional_readout=state.get("conditional_readout")
        increment_scale = state.get("increment_scale")
        drive_feature = state.get("drive_feature")
        rate_fit = state.get("rate_fit")
        for group in state["optimizer"]["param_groups"]:
            group["capturable"] = device.type == "cuda"
        optimizer.load_state_dict(state["optimizer"])
        if state.get("mesh_input_neurons"):
            from modela_mesh_features import preserve_mesh_coordinates
            preserve_mesh_coordinates(model,optimizer,state["mesh_input_neurons"],state.get("geometry_unit_count"),state.get("mesh_levels",1))
            if model.modela_conditional_readout is not None:
                from modela_recurrent_calibration import protect_conditional
                spec=model.modela_conditional_readout
                protect_conditional(model,optimizer,spec["size"],spec["modes"])
        previous = state["field"].to(device=device, dtype=dtype)
        normalized = state["normalized_field"]
        if normalized is not None:
            normalized = normalized.to(device=device, dtype=dtype)
        accepted_index = int(state["step"])
        accepted_updates = int(state.get("updates", 0))
        saved_acceptance = state.get("acceptance", {})
        if accepted_index and not args.test_only:
            for key in ("data_rmse", "physics_tolerance", "boundary_tolerance"):
                old_threshold = saved_acceptance.get(key)
                if old_threshold is not None and old_threshold > getattr(gate, key):
                    raise ValueError("已验收时步使用了更宽松的阈值。请从第 1 步重新验收，可用 --initialize-weights 初始化。")
        pending_index = state.get("pending_step")
        migrating_data = (transfer and state.get("training_objective") != "field_pde_boundary_signed_J_per_step" and
                          accepted_index <= 1 and state.get("interface_activated_at") is None and
                          not state.get("transfer_warm_state") and
                          (state.get("pending_schedule") or {}).get("stage") == "data")
        if transfer and state.get("training_objective") != "field_pde_boundary_signed_J_per_step":
            if accepted_index > 1 or (pending_index is not None and not migrating_data):
                raise ValueError("恢复不同目标的轨迹需使用已验收原首步，或尚未交接的纯数据阶段检查点")
        if pending_index is not None and pending_index > accepted_index:
            saved_controls = state.get("joint_controls")
            if transfer and saved_controls is not None:
                saved_controls = {key: saved_controls.get(key) for key in joint_controls}
            if saved_controls != joint_controls:
                raise ValueError("联合精修的待续检查点需沿用同一训练配置")
            expected_interface = None if interface is None else interface.metadata
            if not migrating_data and state.get("first_step_interface") != expected_interface:
                raise ValueError("续训时界面算子、数据与设置应与待续检查点相同")
            if transfer and pending_index > 1:
                interface.active_frame = interface.bind(pending_index, previous)
            pending_interface = getattr(interface, "active_frame", None) or interface
            if pending_interface is not None:
                pending_interface.activated_at = state.get("interface_activated_at")
                if transfer:
                    pending_interface.data_geometry_trials = state.get("data_geometry_trials",[])
                    pending_interface.data_focus_at = state.get("data_focus_at")
                    pending_interface.data_momentum_pending = state.get("data_momentum_pending", False)
                    pending_interface.data_trial_fraction = state.get("data_trial_fraction", 1.)
                    pending_interface.data_last_lr = state.get("data_last_lr", 0.)
                    pending_interface.data_backtracks = state.get("data_backtracks", 0)
                    pending_interface.data_last_realign = state.get("data_last_realign", False)
                    pending_interface.data_readout_updates = state.get("data_readout_updates", 0)
                    pending_interface.last_data_readout_fraction = state.get("last_data_readout_fraction", 0.)
                    pending_interface.fixed_feature_data_floor = state.get("fixed_feature_data_floor")
                    pending_interface.feature_mode = state.get("feature_mode", "")
                    pending_interface.feature_trial_fraction = state.get("feature_trial_fraction", 1.)
                    pending_interface.feature_last_lr = state.get("feature_last_lr", 0.)
                    pending_interface.feature_backtracks = state.get("feature_backtracks", 0)
                    pending_interface.feature_steps = state.get("feature_steps", 0)
                    pending_interface.feature_realign = state.get("feature_realign", True)
                    pending_interface.head_previous_loss = state.get("head_previous_loss", None)
                    pending_interface.expanded_head_rank = state.get("expanded_head_rank", 0)
                    pending_interface.expanded_head_updates = state.get("expanded_head_updates", 0)
                    pending_interface.last_bias_recovery_at = state.get("last_bias_recovery_at", -1)
                    pending_interface.last_recurrent_recovery_at = state.get("last_recurrent_recovery_at", -1)
                    pending_interface.last_expanded_fraction = state.get("last_expanded_fraction", 0.)
                    pending_interface.full_feature_data_floor = state.get("full_feature_data_floor")
                    pending_interface.spatial_attempted = state.get("spatial_attempted",False)
                    pending_interface.spatial_units = state.get("spatial_units",0)
                    pending_interface.multilevel_attempted = state.get("multilevel_attempted",False)
                    pending_interface.mesh_data_floor = state.get("mesh_data_floor")
                    pending_interface.native_failed_gate = state.get("native_failed_gate",False)
                    pending_interface.profiled_body_updates = state.get("profiled_body_updates", 0)
                    pending_interface.last_profiled_body_lr = state.get("last_profiled_body_lr", 0.)
                if joint_controls is not None:
                    pending_interface.joint_saved = state.get("joint_optimizer_state")
                    pending_interface.first_joint_pass = state.get("first_joint_pass")
                    pending_interface.joint_last_change = state.get("joint_last_change", 0.)
                saved_start = state.get("step1_readout_refine_at")
                if saved_start != refine_at and (saved_start is not None or
                        refine_at is None or refine_at < int(state.get("pending_updates", 0))):
                    raise ValueError("精修续训配置与已有训练轨迹不符")
                pending_interface.precision_origin = state.get("step1_readout_origin")
            if first_only and pending_index != 1:
                raise ValueError("仅训练第 1 步需要第 1 步检查点，此模型已在更新后续时步")
            cursor.index = pending_index
            cursor.updates = int(state.get("pending_updates", 0))
            saved_schedule = state.get("pending_schedule")
            same_rules = (state.get("constraint_schedule_version") == CONSTRAINT_SCHEDULE_VERSION
                          and all(saved_acceptance.get(k) == v for k, v in asdict(gate).items()
                                  if k != "max_updates"))
            if saved_schedule is not None and same_rules:
                cursor.schedule = ConstraintSchedule(**saved_schedule)
            else:
                print(f"Resuming step {pending_index} at update {cursor.updates} in the data stage", flush=True)
        if not np.isclose(state["dt"], dt, rtol=1e-8, atol=0):
            raise ValueError("检查点的时间步长与当前输入不一致")
        if accepted_index > args.train_steps:
            raise ValueError("检查点晚于训练截止步")
    if args.test_only and accepted_index != args.train_steps:
        raise ValueError("test-only 需要训练截止步的检查点")
    if args.rollout_updates:
        if accepted_index != args.train_steps or cursor.index is not None:
            raise ValueError("滚动微调需要已经验收至训练截止步的模型")
        if args.rollout_increment_scale is not None:
            if increment_scale is None:
                # 输出语义从绝对场切换为增量时，从零增量开始学习推进。
                head = model.blocks[-1].ln_mlp2[-1]
                torch.nn.init.zeros_(head.weight)
                torch.nn.init.zeros_(head.bias)
            elif increment_scale != args.rollout_increment_scale:
                raise ValueError("续训增量尺度须与检查点一致")
            increment_scale = args.rollout_increment_scale
        optimizer = torch.optim.Adam(model.parameters(), lr=args.rollout_lr, capturable=device.type == "cuda")
    if increment_scale is not None:
        if not math.isfinite(increment_scale) or increment_scale <= 0:
            raise ValueError("检查点增量尺度须为有限正值")
        model.modela_increment_scale = increment_scale
    if args.rollout_drive_change_weight is not None:
        end_forcing = data.read_input(args.train_steps)[0]
        preceding = (data.read_input(args.train_steps - 1)[0] if args.train_steps > 1
                     else torch.zeros_like(end_forcing))
        drive_feature = (args.rollout_drive_change_weight, drive_change(end_forcing, preceding).item())
    if drive_feature is not None:
        model.modela_drive_feature = drive_feature
    if args.rollout_rate_fit_source is not None:
        rate_fit = fit_increment_amplitudes(
            data, args.rollout_rate_fit_source, args.train_steps, args.rollout_length,
            supervised=args.rollout_supervised_rate_fit,
        )
    if rate_fit is not None:
        coefficients = data.coordinates.new_tensor([rate_fit["intercept"], rate_fit["slope"]])
        if (increment_scale is None or coefficients.shape != (2, 4) or not torch.isfinite(coefficients).all()
                or (coefficients[0] <= 0).any() or not math.isfinite(rate_fit["reference"])):
            raise ValueError("增量幅值标定需要有效的四通道参数和增量解码")
        model.register_buffer("modela_rate_fit", coefficients, persistent=False)
        model.modela_rate_reference = rate_fit["reference"]
    uses_previous_drive = drive_feature is not None or rate_fit is not None
    pair_state = state.get("pair_cursor") if args.resume else None
    if global_updates and (rate_fit is not None or boundary_mode != "soft"):
        raise ValueError("双窗口流程需要 soft 边界模式和直接计算监督残差的模型")
    output = args.output or args.source / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    train_folder, test_folder = output / "train", output / "test"
    prediction_folder = train_folder / "predictions"
    logger = RunLog(train_folder, args.log_every, test_folder=test_folder)
    print(f"output={output.resolve()}", flush=True)
    configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    configuration.update(normalization=asdict(norm), model_args=model_args, coverage=rule.coverage,
                         constraint_schedule_version=CONSTRAINT_SCHEDULE_VERSION,
                         constraint_order=["data", "boundary", "pde", "full"],
                         boundary_mode=boundary_mode,
                         reported_total_loss="data_loss + physics_loss + boundary_loss (unweighted)",
                         effective_increment_scale=increment_scale,
                         first_step_learning_rates=first_step_rates,
                         drive_feature=drive_feature,
                         rate_fit=rate_fit,
                         effective_learning_rates=[group["lr"] for group in optimizer.param_groups])
    if interface is not None:
        configuration["first_step_interface"] = interface.metadata
        if transfer:
            configuration["acceptance_rule"] = "original consecutive full-constraint checks; no update-count floor"
            configuration["training_objective"] = "field_pde_boundary_signed_J_per_step"
            configuration["data_optimizer_policy"] = "gate_balanced_guarded_adam_readout_v3"
            configuration["joint_feasibility_at_handoff"] = interface.joint_feasibility_at_handoff
            configuration["joint_feature_rule"] = "if the original truncated readout cannot meet acceptance, try a double-precision SVD of the same output layer with measured joint loss. Use a backbone joint-loss step when the expanded readout cannot descend."
            configuration["joint_feasibility_rule"] = "Whiten the native head features and project search steps into the original four empirical RMSE bounds. If fixed features stall, try the last native feed-forward linear layer and validate the true recursive prediction."
            configuration["mesh_placement_rule"] = "Use measured four-field loss residuals to choose local functions within existing native units. Require unchanged original gates, lower real combined loss and no degradation of signed J."
            configuration["mesh_conditioning_rule"] = "On a stalled stage, calibrate existing network weights to retain known mesh geometry and the previous predicted fields through the native residual blocks. A recovered model must pass all original gates, reduce original joint loss, and preserve or improve signed J loss."
            configuration["spatial_recovery_rule"] = "Calibrate existing native GELU weights on known mesh coordinates and the network's own activations. Keep a recovered model only when a real joint forward passes every original gate and decreases the measured merit."
            configuration["cold_transfer_rule"] = "With a transfer residual above the data gate, first test a minimum-norm readout computed only from the data loss. Activate the joint stage only after the actual forward meets the original handoff."
            configuration["profiled_body_rule"] = "when full-rank fixed features cannot meet the original gate, use the remaining supervised residual to update the existing backbone; refit the damped head and validate the complete real forward before committing"
            configuration["joint_recovery_merit"] = "original data + PDE + soft boundary + 1e-5 signed J, plus the positive MSE excess above each original component/group gate while recovering"
            configuration["data_readout_fallback"] = "data-residual output-layer least squares when the Adam trust step reaches parameter precision or cannot decrease the loss; verify the existing network forward"
            configuration["data_lr_rule"] = "actual weighted loss Armijo test; measured/predicted decrease sets next trial up to original data Adam rate"
            configuration["data_weight_rule"] = "after only some components pass: half uniform + half softmax(component MSE / handoff RMSE squared); original uniform four-field loss after joint handoff"
            configuration["data_momentum_rule"] = "realign bias-corrected first moment with the new gradient once on activation; retain second moments and step counts"
            configuration["J_normalization"] = "weighted signed FEM vector energy of the same physical step"
            configuration["interface_density_plots"] = False
            configuration["optimized_total_column"] = "training_loss"
            configuration["prediction_fields"] = ["Ax", "Ay", "Az", "phi"]
        if joint_controls is not None:
            configuration["joint_readout_controls"] = joint_controls
        if refine_at is not None:
            configuration["fem_readout_precision"] = dict(start_after_updates=refine_at, damping=0.2,
                singular_cutoff=5e-7, ridge=1e-14, active_losses=["data", "interface_vector", "boundary", "PDE"])
    (output / "config.json").write_text(json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.event("started", **configuration)

    def checkpoint(index, field, scaled, updates):
        frame = getattr(interface, "active_frame", None) or interface
        pending = cursor.index is not None
        return dict(step=index, field=field.detach().cpu(),
                    normalized_field=None if scaled is None else scaled.detach().cpu(),
                    updates=updates, model=model.state_dict(), optimizer=optimizer.state_dict(),
                    normalization=asdict(norm), model_args=model_args, global_node_ids=data.global_ids.tolist(),
                    acceptance=asdict(gate), constraint_schedule_version=CONSTRAINT_SCHEDULE_VERSION,
                    first_step_learning_rates=first_step_rates,
                    first_step_interface=None if interface is None else interface.metadata,
                    interface_activated_at=None if frame is None else frame.activated_at,
                    data_optimizer_policy="gate_balanced_guarded_adam_readout_v3" if transfer else None,
                    data_focus_at=getattr(frame, "data_focus_at", None),
                    data_momentum_pending=getattr(frame, "data_momentum_pending", False),
                    data_trial_fraction=getattr(frame, "data_trial_fraction", 1.),
                    data_last_lr=getattr(frame, "data_last_lr", 0.),
                    data_backtracks=getattr(frame, "data_backtracks", 0),
                    data_last_realign=getattr(frame, "data_last_realign", False),
                    data_readout_updates=getattr(frame, "data_readout_updates", 0),
                    data_geometry_trials=getattr(frame,"data_geometry_trials",[]),
                    last_data_readout_fraction=getattr(frame, "last_data_readout_fraction", 0.),
                    fixed_feature_data_floor=getattr(frame, "fixed_feature_data_floor", None),
                    feature_mode=getattr(frame, "feature_mode", ""),
                    feature_trial_fraction=getattr(frame, "feature_trial_fraction", 1.),
                    feature_last_lr=getattr(frame, "feature_last_lr", 0.),
                    feature_backtracks=getattr(frame, "feature_backtracks", 0),
                    feature_steps=getattr(frame, "feature_steps", 0),
                    feature_realign=getattr(frame, "feature_realign", True),
                    head_previous_loss=getattr(frame, "head_previous_loss", None),
                    expanded_head_rank=getattr(frame, "expanded_head_rank", 0),
                    expanded_head_updates=getattr(frame, "expanded_head_updates", 0),
                    last_bias_recovery_at=getattr(frame, "last_bias_recovery_at", -1),
                    last_recurrent_recovery_at=getattr(frame, "last_recurrent_recovery_at", -1),
                    last_expanded_fraction=getattr(frame, "last_expanded_fraction", 0.),
                    full_feature_data_floor=getattr(frame, "full_feature_data_floor", None),
                    spatial_attempted=getattr(frame,"spatial_attempted",False), spatial_units=getattr(frame,"spatial_units",0),
                    multilevel_attempted=getattr(frame,"multilevel_attempted",False),
                    mesh_data_floor=getattr(frame,"mesh_data_floor",None),
                    native_failed_gate=getattr(frame,"native_failed_gate",False),
                    profiled_body_updates=getattr(frame, "profiled_body_updates", 0),
                    last_profiled_body_lr=getattr(frame, "last_profiled_body_lr", 0.),
                    all_step_strategy=transfer,
                    joint_feasibility_at_handoff=getattr(interface, "joint_feasibility_at_handoff", None),
                    training_objective="field_pde_boundary_signed_J_per_step" if transfer else None,
                    step1_readout_refine_at=refine_at,
                    step1_readout_origin=None if interface is None else interface.precision_origin,
                    dt=dt, coverage=rule.coverage, increment_scale=increment_scale,
                    drive_feature=getattr(model,"modela_drive_feature",None), rate_fit=rate_fit, boundary_mode=boundary_mode,
                    stage1_predictions=str(prediction_folder.resolve()),
                    linear_precision=getattr(model, "modela_linear_precision", "native"),
                    mesh_conditioned=bool(getattr(model,"modela_mesh_conditioned",False)),
                    mesh_input_neurons=list(getattr(model,"modela_mesh_input_neurons",())),
                    geometry_unit_count=getattr(model,"modela_geometry_unit_count",None),
                    mesh_levels=getattr(model,"modela_mesh_levels",1),
                    mesh_stabilized=getattr(model,"modela_mesh_stabilized",False),
                    spatial_increment=getattr(model,"modela_spatial_increment",False),
                    conditional_readout=getattr(model,"modela_conditional_readout",None),
                    joint_controls=joint_controls,
                    joint_optimizer_state=((frame.joint_optimizer.state() if frame.joint_optimizer is not None
                                            else frame.joint_saved) if joint_controls is not None and
                                            (pending or not transfer) else None),
                    first_joint_pass=getattr(frame, "first_joint_pass", None),
                    joint_last_change=getattr(frame, "joint_last_change", 0.))

    first = accepted_index + 1
    pairs = data.prefetch_pairs(first, args.train_steps, dt=dt)

    def report_progress(record):
        logger.progress(record)
        if record.status == "training" and record.updates % args.log_every == 0:
            pending = checkpoint(accepted_index, previous, normalized, accepted_updates)
            pending.update(pending_step=record.index, pending_updates=record.updates,
                           pending_schedule=asdict(cursor.schedule) if cursor.schedule else None,
                           status="pending")
            atomic_checkpoint(train_folder / "latest_pending.pt", pending)

    try:
        if transfer and accepted_index == 1:
            seed_folder = Path(args.resume).parent
            first_plot = seed_folder / "loss_step_00001.png"
            if first_plot.is_file():
                shutil.copy2(first_plot, train_folder / first_plot.name)
            first_history = seed_folder / "resumed_step1_history.csv"
            if not first_history.is_file():
                first_history = seed_folder / "train_history.csv"
            if first_history.is_file():
                shutil.copy2(first_history, train_folder / "resumed_step1_history.csv")
            export_prediction(prediction_folder / "train_00001.mat", 1, dt, data.global_ids, previous)
        if args.resume and global_updates:
            history_folder = (getattr(args, "pair_rollout_anchors", None)
                              or (pair_state["anchors_folder"] if pair_state else None)
                              or state.get("stage1_predictions")
                              or Path(args.resume).parent / "predictions")
            history_folder = Path(history_folder)
            prediction_folder.mkdir(parents=True, exist_ok=True)
            for index in range(1, accepted_index + 1):
                if args.all_window_pairs:
                    prediction = _read_anchor(history_folder, index, data)
                    data.cache_prediction(prediction_folder, index, prediction)
                name = f"train_{index:05d}.mat"
                if not (transfer and index == 1 and accepted_index == 1):
                    shutil.copy2(history_folder / name, prediction_folder / name)
            args.pair_rollout_anchors = prediction_folder
            if pair_state is not None:
                pair_state = dict(pair_state, anchors_folder=str(prediction_folder.resolve()))
        if not args.rollout_updates and not args.test_only and first <= args.train_steps:
            print(f"Pair prefetch on {data.coordinates.device}: starting with steps "
                  f"{first}–{min(first + 1, args.train_steps)}", flush=True)
        if args.rollout_updates:
            def save_rollout_candidate(field, updates, accepted):
                scaled = field / norm.field_reference(field)
                candidate = checkpoint(accepted_index, field, scaled, updates)
                candidate["status"] = "rollout_accepted" if accepted else "rollout_unaccepted"
                name = "rollout_candidate.pt" if accepted else "rollout_unaccepted.pt"
                atomic_checkpoint(train_folder / name, candidate)

            trace, accepted_updates = refine_rollout(
                model, optimizer, data, rule, gate, args, logger, save_rollout_candidate,
            )
            previous = trace[accepted_index]
            normalized = previous / norm.field_reference(previous)
            for index, prediction in trace.items():
                data.cache_prediction(prediction_folder, index, prediction)
                export_prediction(prediction_folder / f"train_{index:05d}.mat",
                                  index, data.input_time(index), data.global_ids, prediction)
        elif not args.test_only and first <= args.train_steps:
            initial_forcing = None
            if uses_previous_drive:
                initial_forcing = data.read_input(accepted_index)[0] if accepted_index else previous[..., :1]
            for result in fit_dataset(
                model, optimizer, data, previous, islice(pairs, args.train_steps - accepted_index), gate,
                physics=rule, on_progress=report_progress, cursor=cursor, initial_forcing=initial_forcing,
                first_step_learning_rates=first_step_rates,
                first_step_interface=interface,
            ):
                previous = result.field
                data.cache_prediction(prediction_folder, result.index, previous)
                normalized = result.normalized_field
                accepted_index = result.index
                accepted_updates = result.updates
                payload = checkpoint(result.index, previous, normalized, accepted_updates)
                export_prediction(prediction_folder / f"train_{result.index:05d}.mat",
                                  result.index, data.read_input(result.index)[1], data.global_ids, previous)
                atomic_checkpoint(train_folder / "latest_accepted.pt", payload)
                if transfer and args.resume and state.get("pending_step") == result.index:
                    from modela_flow_analysis import save_resumed_step_curve
                    save_resumed_step_curve(output,result.index)
        if first_only:
            if accepted_index != 1:
                raise RuntimeError("第 1 时步尚未验收")
            if first > 1:
                export_prediction(prediction_folder / "train_00001.mat", 1, data.input_time(1),
                                  data.global_ids, previous)
                atomic_checkpoint(train_folder / "latest_accepted.pt",
                                  checkpoint(1, previous, normalized, accepted_updates))
            logger.event("completed", last_accepted_step=1, test_steps=0)
            print("Completed time step 1.", flush=True)
            return output
        # 结束第一阶段的两步预取，避免窗口缓存覆盖尚在迭代的测试输入。
        pairs.close()
        if global_updates:
            def save_global(field, updates, complete, pair_cursor):
                nonlocal pair_state
                pair_state = pair_cursor
                candidate = checkpoint(args.train_steps, field, field / norm.field_reference(field), updates)
                candidate.update(status="pair_accepted" if complete else "pair_pending",
                                 pair_cursor=pair_cursor)
                atomic_checkpoint(train_folder / "pair_latest.pt", candidate)
                if pair_cursor["accepted_pair"] is not None:
                    atomic_checkpoint(train_folder / f"pair_{pair_cursor['accepted_pair']:02d}_accepted.pt", candidate)

            previous, normalized, accepted_updates = refine_all_steps(
                model, optimizer, data, rule, gate, args, train_folder, save_global,
                **({"interface": interface} if transfer else {}),
            )
        # 正式权重在测试开始前保存。测试仅观察该参数下的自主滚动。
        payload = checkpoint(accepted_index, previous, normalized, accepted_updates)
        payload["status"] = "accepted"
        if pair_state is not None:
            payload["pair_cursor"] = pair_state
        atomic_checkpoint(train_folder / "model_final.pt", payload)
        frozen_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        pairs = data.prefetch_pairs(args.train_steps + 1, args.total_steps, dt=dt, include_targets=False)
        inputs = data.prediction_inputs(pairs)
        final_uses_drive_history=getattr(model,"modela_drive_feature",None) is not None or rate_fit is not None
        test_initial_forcing = data.read_input(args.train_steps)[0] if final_uses_drive_history else None
        forecasts = rollout_steps(model, previous, data.coordinates, inputs,
                                  normalization=norm, initial_scaled=normalized, project=rule.project,
                                  initial_forcing=test_initial_forcing)
        records = []
        test_previous = previous
        for index, prediction in forecasts:
            forcing, time_s = data.read_input(index)
            target, target_time = data.read_target(index)
            if target_time != time_s:
                raise ValueError("测试标签时间与输入不一致")
            metrics = field_metrics(prediction, target)
            with torch.no_grad():
                residual = rule(prediction, StepContext(index, test_previous, forcing, data.coordinates, dt=dt))
            logger.test(index, time_s, metrics, data_rmse=max(
                (prediction - target).div(norm.field_reference(prediction))
                .square().mean(dim=(0, 1)).sqrt().tolist()),
                pde_loss=residual.loss.item(), boundary_loss=residual.boundary_loss.item(),
                pde_rmse=residual.metric.item(), boundary_rmse=residual.boundary_metric.item(),
                **{f"loss_{name}": value.item() for name, value in residual.components.items()})
            data.cache_prediction(test_folder / "predictions", index, prediction)
            export_prediction(test_folder / "predictions" / f"test_{index:05d}.mat",
                              index, time_s, data.global_ids, prediction)
            records.append(metrics)
            test_previous = prediction
        if not all(torch.equal(value, model.state_dict()[name]) for name, value in frozen_state.items()):
            raise RuntimeError("测试过程中模型状态发生了变化")
        if len(records) != args.total_steps - args.train_steps:
            raise RuntimeError("冻结测试输出的时步数不完整")
        summary = dict(test_steps=len(records), first_step=args.train_steps + 1, last_step=args.total_steps,
                       final=records[-1], max_physical_rmse=np.max(
                           [row["physical_rmse"] for row in records], axis=0).tolist(),
                       weights_unchanged=True)
        test_rows = logger.tests
        summary["all_thresholds_passed"] = all(
            r["data_rmse"] <= args.tolerance
            and r["pde_rmse"] <= args.physics_tolerance
            and r["boundary_rmse"] <= args.boundary_tolerance
            for r in test_rows
        )
        logger.event("completed", **summary)
        from modela_outputs import _clean
        (test_folder / "test_summary.json").write_text(
            json.dumps(_clean(summary), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Completed. Training ended at {accepted_index}, tested {len(records)} steps.", flush=True)
    except (Exception, KeyboardInterrupt) as error:
        logger.event("failed", last_accepted_step=accepted_index, error=str(error))
        if cursor.index is not None and cursor.checkpointable:
            pending = checkpoint(accepted_index, previous, normalized, accepted_updates)
            pending.update(pending_step=cursor.index, pending_updates=cursor.updates,
                           pending_schedule=asdict(cursor.schedule) if cursor.schedule else None, status="failed")
            atomic_checkpoint(train_folder / "interrupted.pt", pending)
        raise
    finally:
        pairs.close()
        logger.close()
    if transfer:
        from modela_flow_analysis import audit
        audit(output)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fem-source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train-steps", type=int, default=185)
    parser.add_argument("--all-step-strategy", action="store_true",
                        help="按首步标志启用有符号 J 监督、软边界、PDE 和阻尼读出，保存损失及原始四场")
    parser.add_argument("--step1-only", action="store_true", help="验收并保存第 1 物理时步后结束")
    parser.add_argument("--total-steps", type=int, default=200)
    parser.add_argument("--max-updates", type=int, default=50000, help="每个单时步累计参数更新上限")
    parser.add_argument("--weight-update-every", type=int, default=20, help="当前约束的调权检查间隔")
    parser.add_argument("--tolerance", type=float, default=5e-3, help="每通道固定尺度归一化 RMSE 门槛")
    parser.add_argument("--physics-tolerance", type=float, default=5e-3)
    parser.add_argument("--boundary-tolerance", type=float, default=5e-3)
    parser.add_argument("--physics-weight", type=float, default=1.0)
    parser.add_argument("--boundary-weight", type=float, default=1.0)
    parser.add_argument("--field-scales", type=float, nargs=4, default=[0.01, 0.01, 0.01, 1.0])
    parser.add_argument("--forcing-scale", type=float, default=2e9)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--step1-boundary-lr", type=float,
                        help="仅第 1 物理时步进入边界阶段后使用此学习率，验收后恢复 --lr")
    parser.add_argument("--step1-interface-operator", type=Path, help="首步静止触头界面离散算子")
    parser.add_argument("--step1-interface-weight", type=float, help="首步界面三分量相对均方误差的权重")
    parser.add_argument("--step1-readout-refine-at", type=int, help="完成指定更新后按同一权重精修线性输出层")
    parser.add_argument("--step1-joint-config", type=Path, help="静止触头首步联合精修的 JSON 配置")
    parser.add_argument("--joint-feasibility-at-handoff", action=argparse.BooleanOptionalAction, default=None,
                        help="从实测纯数据达标起使用一致的联合修正目标，续训默认沿用保存的设置")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initialize-weights", type=Path, help="仅初始化基线网络权重，历史状态和优化器从头开始")
    parser.add_argument("--boundary-mode", choices=["auto", "soft", "hard"], default="auto")
    parser.add_argument("--pair-rollout-updates", "--global-rollout-updates", dest="global_rollout_updates",
                        type=int, default=None, help="每组双窗口更新上限，默认 20000 次，受 max-updates 限制，0 关闭")
    parser.add_argument("--all-window-pairs", action="store_true",
                        help="显式恢复全段逐组双窗口训练。默认只训练末尾两个窗口")
    parser.add_argument("--pair-rollout-truncate", "--global-rollout-truncate", dest="global_rollout_truncate",
                        type=int, help="窗口内反传长度。末组默认 2 步，全段逐组默认 15 步")
    parser.add_argument("--pair-rollout-lr", "--global-rollout-lr", dest="global_rollout_lr",
                        type=float, default=1e-5)
    parser.add_argument("--pair-rollout-anchors", type=Path, help="第一阶段已验收预测目录，窗口起始历史固定")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--rollout-updates", type=int, default=0, help="训练段内连续滚动微调的参数更新上限")
    parser.add_argument("--rollout-min-updates", type=int, default=0, help="允许滚动微调提前结束前的最少更新次数")
    parser.add_argument("--rollout-anchors", type=Path, help="已验收的训练段预测文件目录")
    parser.add_argument("--rollout-start", type=int, help="最早的滚动历史时步，默认训练末步前 45 步")
    parser.add_argument("--rollout-length", type=int, default=15, help="训练滚动时窗步数")
    parser.add_argument("--rollout-truncate", type=int, default=2, help="每次反传保留的连续步数")
    parser.add_argument("--rollout-lr", type=float, default=2e-5, help="滚动微调学习率")
    parser.add_argument("--rollout-phi-weight", type=float, default=1.0, help="仅用于优化的电势数据项相对权重")
    parser.add_argument("--rollout-ax-weight", type=float, default=1.0, help="仅用于优化的 Ax 数据项相对权重")
    parser.add_argument("--rollout-az-weight", type=float, default=1.0, help="仅用于优化的 Az 数据项相对权重")
    parser.add_argument("--rollout-increment-scale", type=float, help="上一步归一化场加上此尺度乘以网络输出")
    parser.add_argument("--rollout-full-batch", action="store_true", help="每次更新平均全部滚动时窗的梯度")
    parser.add_argument("--rollout-drive-change-weight", type=float, help="现有激励通道中增加可观测时步增量的系数")
    parser.add_argument("--rollout-anchor-stride", type=int, default=5, help="相邻滚动时窗的历史时步间隔")
    parser.add_argument("--rollout-increment-weight", type=float, default=0., help="仅用于优化的幅值增量数据项权重")
    parser.add_argument("--rollout-end-data-weight", type=float, default=1., help="仅用于优化的时窗末步数据权重")
    parser.add_argument("--rollout-rate-fit-source", type=Path, help="用于拟合增量幅值的已验收训练预测目录")
    parser.add_argument("--rollout-supervised-rate-fit", action="store_true", help="以训练段原始增量残差拟合幅值系数")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())

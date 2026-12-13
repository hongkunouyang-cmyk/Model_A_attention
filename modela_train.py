"""逐时步验收和滚动预测。运行 --demo 在合成数据上验证训练和测试流程。"""

import argparse
from collections.abc import Callable, Iterable, Iterator
import csv
from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn

from modela_backbone import build_transolver
from modela_generate_data import ConductorNormalization, SplitData, TrainingStep, assemble_fx, conductor_steps
from modela_physics import ConductorPointConstraints, PhysicsRule, StepContext, demo_mean_balance

CONSTRAINT_SCHEDULE_VERSION = 3


@dataclass(frozen=True)
class Acceptance:
    data_rmse: float              # 每个通道的 RMSE 均须达标
    max_updates: int              # 每个物理步的参数更新上限
    physics_tolerance: float | None = None
    physics_weight: float = 1.0
    boundary_tolerance: float | None = None
    boundary_weight: float = 1.0
    weight_update_every: int | None = None

    def __post_init__(self):
        values = [self.data_rmse, self.physics_weight, self.boundary_weight]
        if self.physics_tolerance is not None:
            values.append(self.physics_tolerance)
        if self.boundary_tolerance is not None:
            values.append(self.boundary_tolerance)
        if any(x < 0 or not math.isfinite(x) for x in values):
            raise ValueError("阈值和权重须为非负有限数")
        if self.max_updates < 1:
            raise ValueError("max_updates 须大于零")
        if self.weight_update_every is not None and (
            self.weight_update_every < 1 or self.physics_tolerance is None or self.boundary_tolerance is None
        ):
            raise ValueError("分阶段训练需要正数调权间隔以及 PDE 和边界验收阈值")


@dataclass
class ConstraintSchedule:
    """记录下一次评估之前的调权状态。fraction 是当前阶段已打开的权重比例。"""

    stage: str = "data"
    fraction: float = 0.
    last_check: int = 0
    passes: int = 0
    good_checks: int = 0
    bad_checks: int = 0
    reduced: bool = False
    pde_start: float = .1
    boundary_start: float = .05

    def weights(self, gate):
        bc = self.fraction if self.stage == "boundary" else float(self.stage in ("pde", "full"))
        pde = self.fraction if self.stage in ("pde", "full") else 0.
        return pde * gate.physics_weight, bc * gate.boundary_weight

    def enter(self, stage, fraction, updates):
        self.stage, self.fraction, self.last_check = stage, fraction, updates
        self.passes = self.good_checks = self.bad_checks = 0
        self.reduced = False

    def assess(self, updates, data, pde, boundary, gate):
        """以未加权 RMSE 决定下一次实际参数更新使用的权重。"""
        data_ok = data <= gate.data_rmse
        if self.stage == "data":
            self.passes = self.passes + 1 if data_ok else 0
            if self.passes >= 2:
                self.enter("boundary", self.boundary_start, updates)
            return False

        joint_ok = data_ok and boundary <= gate.boundary_tolerance
        if self.stage == "boundary" and self.fraction == 1:
            self.passes = self.passes + 1 if joint_ok else 0
            if self.passes >= 2:
                self.enter("pde", self.pde_start, updates)
                return False
        if self.stage == "full":
            self.passes = self.passes + 1 if joint_ok and pde <= gate.physics_tolerance else 0
            if self.passes >= 2:
                return True

        if updates - self.last_check < gate.weight_update_every:
            return False
        self.last_check = updates
        opening_boundary = self.stage == "boundary"
        protected_ok = data_ok if opening_boundary else joint_ok
        self.good_checks = self.good_checks + 1 if protected_ok else 0
        self.bad_checks = 0 if protected_ok else self.bad_checks + 1
        if protected_ok:
            self.reduced = False
            if self.fraction < 1:
                increment = .05 if opening_boundary else .1
                self.fraction = min(1., round(self.fraction + increment, 10))
                if not opening_boundary and self.fraction == 1:
                    self.enter("full", 1., updates)
        else:
            if not opening_boundary and self.fraction == 0:
                self.enter("boundary", 1. if data_ok else .5, updates)
                return False
            self.stage = "boundary" if opening_boundary else "pde"
            self.fraction = (self.fraction / 2 if opening_boundary else
                             max(0., round(self.fraction - .05, 10)))
            self.passes = 0
            self.reduced = True
        return False


@dataclass
class TrainingCursor:
    """仅在优化器已完成更新时允许保存，用于恢复同一步的验收与计数。"""

    index: int | None = None
    updates: int = 0
    schedule: ConstraintSchedule | None = None
    checkpointable: bool = True


@dataclass(frozen=True)
class AcceptedStep:
    index: int
    updates: int
    field: Tensor
    data_rmse: tuple[float, ...]
    physics_metric: float | None
    normalization: ConductorNormalization | None = None
    residual_scale: tuple[float, ...] | None = None
    normalized_field: Tensor | None = None


@dataclass(frozen=True)
class StepProgress:
    index: int
    updates: int
    status: str
    total_loss: float             # 日志中的未加权和：data + PDE + boundary
    data_loss: float
    data_rmse: tuple[float, ...]
    physics_loss: float | None
    physics_metric: float | None
    boundary_loss: float | None = None
    boundary_metric: float | None = None
    physical_rmse: tuple[float, ...] = ()
    relative_l2: tuple[float, ...] = ()
    max_abs_error: tuple[float, ...] = ()
    components: dict[str, float] = field(default_factory=dict)
    stage: str = "fixed"
    physics_weight: float = 1.
    boundary_weight: float = 1.


class StepNotAccepted(RuntimeError):
    """达到本步优化上限。调用者可检查指标或读取上一个已验收的结果。"""


def drive_change(current: Tensor, previous: Tensor) -> Tensor:
    """取激励节点上 I 的有符号时步增量，保留批次轴。"""
    active = (current != 0) | (previous != 0)
    count = active.sum(dim=1, keepdim=True).clamp_min(1)
    return (current - previous).sum(dim=1, keepdim=True) / count


def _predict(model, ctx, normalization, previous_scaled, project=None):
    forcing = ctx.forcing
    drive_feature = getattr(model, "modela_drive_feature", None)
    rate_fit = getattr(model, "modela_rate_fit", None)
    if drive_feature is not None or rate_fit is not None:
        if ctx.previous_forcing is None:
            raise ValueError("激励增量特征需要上一步已知激励")
        change = drive_change(forcing, ctx.previous_forcing)
    if drive_feature is not None:
        weight, reference = drive_feature
        forcing = forcing + weight * (change - reference)
    if normalization is None:
        inputs = {"fx": assemble_fx(ctx.previous, forcing), "embedding": ctx.embedding, "time": ctx.time}
    else:
        inputs = normalization.model_inputs(
            ctx.previous, forcing, ctx.embedding, ctx.time, previous_scaled=previous_scaled
        )
    output = model(inputs["fx"], embedding=inputs["embedding"], time=inputs.get("time"))
    if output.shape != ctx.previous.shape:
        raise ValueError(f"输出 {output.shape} 与状态 {ctx.previous.shape} 不匹配")
    increment_scale = getattr(model, "modela_increment_scale", None)
    if increment_scale is not None:
        history = inputs["fx"][..., :output.size(-1)]
        if rate_fit is None:
            output = history + increment_scale * output
        else:
            if project is not None:
                field_scale = 1. if normalization is None else normalization.field_reference(output)
                output = project(output * field_scale) / field_scale
            direction_rms = output.square().mean(dim=1, keepdim=True).clamp_min(1e-12).sqrt()
            intercept, slope = rate_fit
            amplitude = intercept + slope * (change - model.modela_rate_reference)
            amplitude = torch.maximum(amplitude, .05 * intercept)
            output = history + output * (amplitude / direction_rms)
    prediction = output if normalization is None else normalization.decode_prediction(output)
    if project is not None:
        prediction = project(prediction)
        output = prediction if normalization is None else prediction / normalization.field_reference(prediction)
    if not torch.isfinite(prediction).all():
        raise FloatingPointError(f"时步 {ctx.index} 的预测含非有限值")
    return output, prediction


def _loss_terms(model, ctx, normalization, previous_scaled, target, mask, scale, physics, *,
                compute_physics=True):
    """各项按原尺度计算；评估时始终计算所有可用的约束。"""
    output, prediction = _predict(model, ctx, normalization, previous_scaled,
                                  getattr(physics, "project", None))
    error = (prediction[:, mask, :] - target) / scale
    channel_mse = error.square().mean(dim=(0, 1))
    if not torch.isfinite(channel_mse).all():
        raise FloatingPointError(f"时步 {ctx.index} 的数据损失无效")
    term = None
    if physics is not None and compute_physics:
        term = physics(prediction, ctx)
        if term.loss.ndim != 0 or term.metric.ndim != 0:
            raise ValueError("物理 loss 和 metric 均须为标量")
        if not torch.isfinite(term.loss) or not torch.isfinite(term.metric) or term.metric < 0:
            raise FloatingPointError(f"时步 {ctx.index} 的物理损失或验收指标无效")
        if term.boundary_loss is not None:
            if (term.boundary_loss.ndim != 0 or term.boundary_metric is None
                    or term.boundary_metric.ndim != 0 or not torch.isfinite(term.boundary_loss)
                    or not torch.isfinite(term.boundary_metric) or term.boundary_metric < 0):
                raise ValueError("边界损失与验收指标无效")
    return output, prediction, channel_mse, term


def data_gate_split(channel_mse, threshold):
    passed = channel_mse.detach() <= threshold ** 2
    return bool((passed.any() & ~passed.all()).item())


def gate_channel_weights(channel_mse, threshold):
    """保留一半均匀监督，另一半按实际残差相对交接门槛的 softmax 分配。"""
    scores = channel_mse.detach().double() / threshold ** 2
    shares = torch.softmax(scores, dim=0)
    return (.5 * (shares + 1. / shares.numel())).to(channel_mse)


def data_objective(channel_mse, weights=None):
    return channel_mse.mean() if weights is None else torch.sum(channel_mse * weights.to(channel_mse))


@torch.no_grad()
def realign_adam_first_moment(optimizer):
    """权重首次调整时以新损失梯度校准一阶矩，原二阶矩和偏差校正计数继续使用。"""
    for group in optimizer.param_groups:
        beta = group["betas"][0]
        for parameter in group["params"]:
            state = optimizer.state.get(parameter)
            if parameter.grad is not None and state and "exp_avg" in state:
                correction = 1. - beta ** state["step"]
                state["exp_avg"].copy_(parameter.grad * correction)


@torch.no_grad()
def guarded_adam_step(optimizer, measure_loss, baseline, trial_fraction, *, realign=False):
    """用同一份实际损失核验 Adam 候选，成功时才提交参数和本次动量。"""
    params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    if not params or not math.isfinite(baseline) or not 0. < trial_fraction <= 1.:
        raise ValueError("Adam 候选需要有限基准损失、可训练参数和有效的试探比例")
    origins = [p.detach().clone() for p in params]
    saved = {}
    for p in params:
        state = optimizer.state.get(p)
        if state:
            saved[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}

    def restore():
        for p, origin in zip(params, origins, strict=True):
            p.copy_(origin)
            if p not in saved:
                optimizer.state.pop(p, None)
            else:
                optimizer.state[p] = {k: v.clone() if torch.is_tensor(v) else v for k, v in saved[p].items()}

    accepted = False
    trials = 0
    try:
        for attempt, align in enumerate((True,) if realign else (False, True)):
            if attempt:
                restore()
            if align:
                realign_adam_first_moment(optimizer)
            optimizer.step()
            changes = [p.detach() - base for p, base in zip(params, origins, strict=True)]
            slope = torch.stack([(p.grad * d).sum(dtype=torch.float64)
                                 for p, d in zip(params, changes, strict=True)]).sum().item()
            if not math.isfinite(slope) or slope >= 0.:
                continue
            fraction = 1. if attempt else trial_fraction
            while fraction >= torch.finfo(torch.float64).eps:
                if fraction != 1.:
                    for p, base, d in zip(params, origins, changes, strict=True):
                        p.copy_(base).add_(d, alpha=fraction)
                try:
                    candidate = float(measure_loss())
                except FloatingPointError:
                    candidate = math.inf
                predicted_decrease = -fraction * slope
                if math.isfinite(candidate) and candidate < baseline and baseline-candidate >= 1e-4*predicted_decrease:
                    ratio = (baseline-candidate) / predicted_decrease
                    factor = 2. if ratio >= 1. else max(.5, min(2., .5/(1.-ratio)))
                    accepted = True
                    return fraction, min(1., fraction*factor), trials, align
                trials += 1
                if math.isfinite(candidate):
                    curvature = candidate-baseline-fraction*slope
                    shrink = max(.1, min(.5, .5*predicted_decrease/curvature)) if curvature > 0 else .5
                else:
                    shrink = .25
                fraction *= shrink
        raise StepNotAccepted("Adam 在保留及重新校准一阶矩后都未找到可分辨的实际损失下降步")
    finally:
        if not accepted:
            restore()


def _objective(model, ctx, normalization, previous_scaled, target, mask, scale, physics, weight,
               boundary_weight=1.0, *, data_weights=None):
    """仅在参数更新时组装带权重的目标。"""
    output, prediction, channel_mse, term = _loss_terms(
        model, ctx, normalization, previous_scaled, target, mask, scale, physics,
        compute_physics=bool(weight or boundary_weight),
    )
    loss = data_objective(channel_mse, data_weights)
    if term is not None:
        if weight:
            if not term.loss.requires_grad:
                raise ValueError("物理损失已脱离计算图，不能参与反传")
            loss = loss + weight * term.loss
        if boundary_weight and term.boundary_loss is not None:
            if not term.boundary_loss.requires_grad:
                raise ValueError("边界损失已脱离计算图")
            loss = loss + boundary_weight * term.boundary_loss
    if not torch.isfinite(loss):
        raise FloatingPointError(f"时步 {ctx.index} 的总损失无效")
    return output, prediction, loss, channel_mse.detach(), term


def field_metrics(prediction, target):
    """逐通道的物理单位误差；零参考场的相对 L2 记为 NaN。"""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("预测与标签必须是同形状的 [B,N,C]")
    with torch.no_grad():
        error = prediction.detach().double() - target.detach().double()
        if not torch.isfinite(error).all():
            raise ValueError("评价输入含非有限值")
        mse = error.square().mean(dim=(0, 1))
        reference = target.detach().double().square().mean(dim=(0, 1))
        relative = torch.where(reference > 0, (mse / reference).sqrt(), float("nan"))
        rmse, relative, maximum = torch.stack((mse.sqrt(), relative, error.abs().amax(dim=(0, 1)))).tolist()
        return dict(physical_rmse=tuple(rmse), relative_l2=tuple(relative), max_abs_error=tuple(maximum))


def fit_steps(
    model: nn.Module, optimizer: torch.optim.Optimizer, initial: Tensor,
    embedding: Tensor, steps: Iterable[TrainingStep], acceptance: Acceptance, *,
    physics: PhysicsRule | None = None, node_mask: Tensor | None = None,
    data_scale: Tensor | None = None,
    on_progress: Callable[[StepProgress], None] | None = None,
    cursor: TrainingCursor | None = None,
    initial_forcing: Tensor | None = None,
    first_step_learning_rates: tuple[float, float] | None = None,
    first_step_interface=None,
) -> Iterator[AcceptedStep]:
    """沿给定顺序训练，每次 yield 一个已验收时步。接口接收同设备浮点张量。
    
    node_mask 为 [N] 布尔监督掩码，默认全部节点；物理规则可访问整个场。
    数据残差和验收使用固定的通道参考量，优先采用显式给出的 data_scale。
    物理规则和返回的 field 使用原始单位。网络复用已验收的归一化输出。
    on_progress 接收每步初值及每次参数更新后的验收指标。
    first_step_learning_rates 可为物理第 1 步指定数据阶段和开启约束后的学习率。
    不传 physics 表示仅使用数据损失；时步验收失败将抛出异常并停止推进。
    """
    if initial.ndim != 3 or embedding.ndim != 3 or embedding.shape[:2] != initial.shape[:2]:
        raise ValueError("初态和嵌入需为 [B,N,C/E] 且批次、节点轴一致")
    if not initial.is_floating_point() or min(initial.shape) == 0:
        raise ValueError("初态应为非空浮点张量")
    if first_step_learning_rates is not None and (
        len(first_step_learning_rates) != 2 or acceptance.weight_update_every is None
        or any(not math.isfinite(rate) or rate <= 0 for rate in first_step_learning_rates)
    ):
        raise ValueError("第 1 步分阶段学习率需要正的两个学习率和已启用的分阶段约束")
    if physics is None and (acceptance.physics_tolerance is not None or acceptance.boundary_tolerance is not None):
        raise ValueError("设置物理验收阈值时必须提供物理方程")
    mask = slice(None)
    if node_mask is not None:
        if node_mask.shape != (initial.size(1),) or node_mask.dtype != torch.bool or not node_mask.any():
            raise ValueError("node_mask 应为 [N] 布尔向量且包含监督节点")
        mask = node_mask.nonzero(as_tuple=True)[0].to(initial.device)
    if data_scale is not None:
        data_scale = data_scale.detach().to(initial)
        if (data_scale.shape != (initial.size(-1),) or not torch.isfinite(data_scale).all()
                or (data_scale <= 0).any()):
            raise ValueError("data_scale 须为 [C] 的有限正数")
    if not torch.isfinite(initial).all() or not torch.isfinite(embedding).all():
        raise ValueError("初态和节点嵌入必须是有限值")

    previous = initial.detach().clone()
    previous_forcing = initial_forcing
    previous_scaled = None
    previous_normalization = None
    if cursor is None:
        cursor = TrainingCursor()
    last_index = None
    for ordinal, step in enumerate(steps, start=1):
        index = ordinal if step.index is None else step.index
        if cursor.index is not None and cursor.index != index:
            raise ValueError(f"待续训的时步 {cursor.index} 与当前步 {index} 不一致")
        cursor.index = index
        if cursor.updates < 0 or cursor.updates > acceptance.max_updates:
            raise ValueError("已有更新次数超出本次时步更新上限")
        if acceptance.weight_update_every is not None and cursor.schedule is None:
            cursor.schedule = ConstraintSchedule(last_check=cursor.updates)
        if last_index is not None and index != last_index + 1:
            raise ValueError("逐时步训练需要连续递增的时步编号")
        last_index = index
        if step.target.shape != previous.shape:
            raise ValueError(f"时步 {index}: target 应与初态同形状")
        if step.forcing.ndim != 3 or step.forcing.shape[:2] != previous.shape[:2]:
            raise ValueError(f"时步 {index}: forcing 应为 [B,N,F]")
        if step.time is not None and step.time.shape != (initial.size(0),):
            raise ValueError(f"时步 {index}: time 应为 [B]")
        if not torch.isfinite(step.forcing).all():
            raise ValueError(f"时步 {index} 的激励含非有限值")
        ctx = StepContext(index, previous, step.forcing.detach(), embedding, step.time, step.dt, previous_forcing)
        history = previous_scaled if step.normalization == previous_normalization else None
        target = step.target.detach()[:, mask, :]
        if not torch.isfinite(target).all():
            raise ValueError(f"时步 {index} 的监督节点含非有限标签")
        if data_scale is not None:
            scale = data_scale
        elif step.normalization is not None:
            scale = step.normalization.field_reference(initial)
        else:
            scale = initial.new_ones(initial.size(-1))

        transfer = getattr(first_step_interface, "transfer", False)
        interface = first_step_interface if index == 1 else None
        if transfer and index != 1:
            frame = getattr(first_step_interface, "active_frame", None)
            if frame is None or frame.index != index:
                frame = first_step_interface.bind(index, previous)
                first_step_interface.active_frame = frame
            interface = frame
        joint_controls = getattr(interface, "joint_controls", None)
        supervise_current = interface is not None and getattr(interface, "supervise_interface", True)
        if interface is not None and ((node_mask is not None and not node_mask.all()) or (index == 1 and ctx.previous.count_nonzero()) or
                                      getattr(physics, "boundary_mode", None) != "soft"):
            raise ValueError("首步界面拟合需要全导体监督、零初态和软边界")
        # 先检查当前权重，随后每次更新都重新前向确认。保存与验收使用同一次预测。
        for updates in range(cursor.updates, acceptance.max_updates + 1):
            schedule = cursor.schedule
            interface_active = interface is not None and interface.activated_at is not None
            if (index == 1 or transfer) and first_step_learning_rates is not None:
                rate = first_step_learning_rates[0 if schedule.stage == "data" and not interface_active else 1]
                for group in optimizer.param_groups:
                    group["lr"] = rate
            weights = ((acceptance.physics_weight, acceptance.boundary_weight) if schedule is None
                       else schedule.weights(acceptance))
            model.eval()
            # 保持自动微分可用，便于物理规则按需对坐标或场求导。
            joint_solver = getattr(interface, "joint_optimizer", None)
            if joint_solver is None:
                with torch.enable_grad():
                    output, pred, channel_mse, term = _loss_terms(
                        model, ctx, step.normalization, history, target, mask, scale, physics)
            else:
                with torch.no_grad():
                    output, pred = joint_solver.field(step.normalization, physics)
                    if updates % 250 == 0:
                        _, full_prediction = _predict(model, ctx, step.normalization, history, physics.project)
                        torch.testing.assert_close(pred, full_prediction, rtol=0, atol=0)
                    channel_mse = ((pred[:, mask, :] - target) / scale).square().mean(dim=(0, 1))
                    term = physics(pred, ctx)
            channel_mse = channel_mse.detach()
            rms = channel_mse.sqrt()
            metric = None if term is None else term.metric.detach().item()
            boundary_metric = None if term is None or term.boundary_metric is None else term.boundary_metric.item()
            if acceptance.boundary_tolerance is not None and boundary_metric is None:
                raise ValueError("设置边界验收阈值时需要边界指标")
            next_schedule = None
            if joint_controls is not None and (interface_active or rms.max().item() <= interface.activate_rmse):
                if not interface_active:
                    interface.activated_at = updates
                    interface_active = True
                    if transfer:
                        for group in optimizer.param_groups:
                            group["lr"] = first_step_learning_rates[1]
                if schedule.stage != "full":
                    schedule.enter("full", 1., updates)
                weights = (acceptance.physics_weight, acceptance.boundary_weight)
                next_schedule = replace(schedule)
                good = (rms.max().item() <= acceptance.data_rmse and metric <= acceptance.physics_tolerance
                        and boundary_metric <= acceptance.boundary_tolerance)
                next_schedule.passes = schedule.passes + 1 if good else 0
                reached = next_schedule.passes >= 2
                if reached and interface.first_joint_pass is None:
                    interface.first_joint_pass = updates
                accepted = reached
                if reached and not transfer:
                    # 原首步等预算复现实验允许在通过之后继续；全流程使用正常的连续验收。
                    accepted = (updates >= joint_controls["minimum_updates"] and
                                updates - interface.first_joint_pass >= joint_controls["after_accept"])
            elif schedule is not None:
                # 快照对应当前权重；同一次评估在续训时不会被累计两次。
                next_schedule = replace(schedule)
                accepted = next_schedule.assess(updates, rms.max().item(), metric, boundary_metric, acceptance)
            else:
                accepted = ((rms <= acceptance.data_rmse).all().item()
                            and (acceptance.physics_tolerance is None or metric <= acceptance.physics_tolerance)
                            and (acceptance.boundary_tolerance is None or boundary_metric <= acceptance.boundary_tolerance))
            joint_value = None
            if transfer and interface_active:
                joint_value = (channel_mse.mean().item() + term.loss.item() + term.boundary_loss.item()
                               + interface.coefficient * interface.relative_mse(pred.detach()).item())
                if (getattr(interface,"joint_feasibility_at_handoff",False) and not good and not interface.feature_mode):
                    interface.feature_mode = "joint_feasibility"
                    interface.feature_realign = True
                    interface.feature_trial_fraction = 1.
                    interface.head_previous_loss = None
                    interface.joint_optimizer = interface.joint_saved = None
                if (not good and interface.joint_optimizer is not None and interface.head_previous_loss is not None
                        and interface.head_previous_loss-joint_value <= torch.finfo(pred.dtype).eps*joint_value):
                    interface.feature_mode = "joint_stationary"
                    interface.feature_realign = True
                    interface.feature_trial_fraction = 1.
                    interface.head_previous_loss = None
                    interface.joint_optimizer = interface.joint_saved = None
            data_weights = None
            if transfer and not interface_active:
                if interface.data_focus_at is None and data_gate_split(channel_mse, interface.activate_rmse):
                    interface.data_focus_at = updates
                    interface.data_momentum_pending = True
                if interface.data_focus_at is not None:
                    data_weights = gate_channel_weights(channel_mse, interface.activate_rmse)
            exhausted = updates == acceptance.max_updates
            if on_progress is not None:
                status = "accepted" if accepted else "limit_reached" if exhausted else "training"
                components = {}
                if term is not None and term.components:
                    values = torch.stack(tuple(term.components.values())).detach().tolist()
                    components = dict(zip(term.components, values))
                if supervise_current:
                    j_mse = interface.relative_mse(pred.detach()).item()
                    components["interface_vector_relative_mse"] = j_mse
                    components["weighted_interface_vector"] = interface.coefficient * j_mse if interface_active else 0.
                    if joint_controls is not None:
                        components["interface_vector_unweighted_cells"] = interface.unweighted_relative_mse(pred.detach()).item()
                if joint_controls is not None:
                    components["joint_readout_parameter_change"] = interface.joint_last_change
                if transfer:
                    components["learning_rate"] = optimizer.param_groups[0]["lr"]
                    applied_rate = interface.data_last_lr or optimizer.param_groups[0]["lr"]
                    components["applied_adam_lr"] = 0. if interface_active else applied_rate
                    components["joint_active"] = float(interface_active)
                    components["joint_trigger_update"] = interface.activated_at if interface_active else -1
                    shares = data_weights.tolist() if data_weights is not None else [1./len(rms)] * len(rms)
                    for name, share in zip(("Ax", "Ay", "Az", "phi"), shares, strict=True):
                        components["data_weight_" + name] = share
                    components["data_focus_at"] = -1 if interface.data_focus_at is None else interface.data_focus_at
                    components["data_momentum_realign_pending"] = float(interface.data_momentum_pending and not interface_active)
                    components["last_guarded_adam_lr"] = interface.data_last_lr
                    components["next_guarded_adam_lr"] = first_step_learning_rates[0]*interface.data_trial_fraction if not interface_active else 0.
                    components["last_guarded_adam_backtracks"] = interface.data_backtracks
                    components["last_guarded_adam_realigned"] = float(interface.data_last_realign)
                    components["data_readout_updates"] = interface.data_readout_updates
                    components["last_data_readout_fraction"] = interface.last_data_readout_fraction
                    components["joint_feature_active"] = float(interface.feature_mode in ("data_floor", "joint_stationary"))
                    components["expanded_head_rank"] = interface.expanded_head_rank
                    components["expanded_head_updates"] = interface.expanded_head_updates
                    components["last_bias_recovery_update"] = getattr(interface, "last_bias_recovery_at", -1)
                    components["last_recurrent_recovery_update"] = getattr(interface, "last_recurrent_recovery_at", -1)
                    components["last_expanded_fraction"] = interface.last_expanded_fraction
                    components["persistent_mesh_features"] = float(getattr(model,"modela_mesh_conditioned",False))
                    components["spatial_units_calibrated"] = getattr(interface,"spatial_units",0)
                    mesh_floor=getattr(interface,"mesh_data_floor",None)
                    components["mesh_data_floor_max"]=max(mesh_floor) if mesh_floor is not None else -1.
                    components["mesh_feature_blocks"] = getattr(model,"modela_mesh_levels",int(components["persistent_mesh_features"]))
                    components["profiled_body_updates"] = interface.profiled_body_updates
                    components["last_profiled_body_lr"] = interface.last_profiled_body_lr
                    full_floor = interface.full_feature_data_floor or [-1.]*4
                    for name, value in zip(("Ax", "Ay", "Az", "phi"), full_floor, strict=True):
                        components["full_head_data_floor_" + name] = value
                    components["joint_feature_updates"] = interface.feature_steps
                    components["last_feature_adam_lr"] = interface.feature_last_lr
                    components["last_feature_backtracks"] = interface.feature_backtracks
                    floor = interface.fixed_feature_data_floor
                    for name, value in zip(("Ax", "Ay", "Az", "phi"), floor or [-1.]*4, strict=True):
                        components["fixed_head_data_floor_" + name] = value
                    if interface.feature_mode in ("data_floor", "joint_stationary") and interface.feature_last_lr:
                        components["applied_adam_lr"] = interface.feature_last_lr
                    optimized_data = data_objective(channel_mse, data_weights).item()
                    components["optimized_data_loss"] = optimized_data
                    repair_penalty = 0.
                    if interface_active and (interface.feature_mode or getattr(interface,"joint_feasibility_at_handoff",False)):
                        from modela_constrained_readout import violation_penalty
                        repair_penalty = violation_penalty(channel_mse, term, physics, acceptance).detach().item()
                    components["joint_repair_penalty"] = repair_penalty
                    components["optimized_objective"] = (optimized_data + weights[0] * term.loss.item()
                        + weights[1] * term.boundary_loss.item() + components["weighted_interface_vector"] + repair_penalty)
                data_loss = channel_mse.mean().item()
                physics_loss = None if term is None else term.loss.detach().item()
                boundary_loss = None if term is None or term.boundary_loss is None else term.boundary_loss.detach().item()
                raw_total = sum(v for v in (data_loss, physics_loss, boundary_loss) if v is not None)
                on_progress(StepProgress(
                    index=index, updates=updates, status=status, total_loss=raw_total,
                    data_loss=data_loss, data_rmse=tuple(rms.tolist()),
                    physics_loss=physics_loss, physics_metric=metric, boundary_loss=boundary_loss,
                    boundary_metric=boundary_metric,
                    stage=schedule.stage if schedule else "fixed",
                    physics_weight=weights[0], boundary_weight=weights[1],
                    components=components,
                    **field_metrics(pred[:, mask, :], target),
                ))
            del term
            if accepted:
                if joint_solver is not None:
                    with torch.no_grad():
                        output, full_prediction = _predict(model, ctx, step.normalization, history, physics.project)
                    torch.testing.assert_close(pred, full_prediction, rtol=0, atol=0)
                    pred = full_prediction
                if (index == 1 or transfer) and first_step_learning_rates is not None:
                    for group in optimizer.param_groups:
                        group["lr"] = first_step_learning_rates[0]
                previous = pred.detach().clone()
                previous_forcing = ctx.forcing
                previous_scaled = None if step.normalization is None else output.detach().clone()
                previous_normalization = step.normalization
                del output, pred
                cursor.index, cursor.updates, cursor.schedule = None, 0, None
                yield AcceptedStep(index, updates, previous.clone(), tuple(rms.tolist()), metric,
                                   step.normalization, tuple(scale.tolist()),
                                   None if previous_scaled is None else previous_scaled.clone())
                break
            del output, pred
            if exhausted:
                raise StepNotAccepted(
                    f"时步 {index} 已更新 {updates} 次，仍未达标。"
                    f"各通道 RMSE={rms.tolist()}，物理指标={metric}，边界指标={boundary_metric}"
                )
            if joint_controls is not None and interface_active:
                if transfer:
                    predict = lambda: _predict(model, ctx, step.normalization, history, physics.project)
                    if interface.feature_mode:
                        if not good and getattr(interface, "last_bias_recovery_at", -1) == updates:
                            from modela_bias_recovery import correct_stalled_bias
                            from modela_constrained_readout import FieldRecord

                            def bias_records():
                                return [FieldRecord(index, ctx, target, predict()[1])]

                            continuation = correct_stalled_bias(model, optimizer, bias_records, physics,
                                                                interface, scale, acceptance, joint_controls)
                            if continuation is not None:
                                interface.joint_last_change = continuation["change"]
                                interface.last_bias_recovery_at = updates + 1
                                interface.expanded_basis = None
                                interface.full_feature_data_floor = interface.fixed_feature_data_floor = None
                                cursor.updates, cursor.schedule = updates + 1, next_schedule
                                cursor.checkpointable = True
                                continue
                        from modela_constrained_readout import correct_single_head, violation_penalty
                        from modela_feature_update import update_features
                        cursor.checkpointable = False
                        fraction, change = correct_single_head(
                            model, predict, ctx, target, scale, physics, acceptance, interface)
                        if not fraction:
                            from modela_constrained_readout import FieldRecord
                            from modela_profiled_update import balance_history, profiled_body_step

                            def profile_records():
                                _, field = predict()
                                return [FieldRecord(index,ctx,target,field)]

                            def profile_gradient(bad):
                                _, field = predict()
                                mse = ((field[:, mask, :] - target)/scale).square().mean(dim=(0,1))
                                if bad.any():
                                    profiled_loss = mse[bad[0]].sum()
                                else:
                                    terms = physics(field,ctx)
                                    profiled_loss = (mse.mean() + terms.loss + terms.boundary_loss
                                        + interface.coefficient*interface.relative_mse(field)
                                        + violation_penalty(mse,terms,physics,acceptance))
                                profiled_loss.backward()

                            from modela_native_mlp_update import correct_last_mlp
                            from modela_spatial_update import calibrate_spatial_units
                            result = None
                            protected = bool(getattr(model,"modela_geometry_hooks",None))
                            levels = getattr(model,"modela_mesh_levels",1)
                            if levels==1 and not getattr(interface, "spatial_attempted", False):
                                interface.spatial_attempted = True
                                if protected:
                                    from modela_adaptive_mesh import adapt_mesh_centers
                                    result=adapt_mesh_centers(model,optimizer,profile_records,physics,interface,
                                                              scale,acceptance,joint_controls)
                                else:
                                    from modela_mesh_features import initialize_mesh_weights
                                    result = initialize_mesh_weights(model,optimizer,profile_records,physics,interface,
                                                                     scale,acceptance,joint_controls)
                                    if result is None:
                                        result = calibrate_spatial_units(model,optimizer,profile_records,physics,interface,
                                                                         scale,acceptance,joint_controls)
                            mesh_floor=getattr(interface,"mesh_data_floor",None)
                            unresolved=(mesh_floor is not None and max(mesh_floor)>acceptance.data_rmse
                                        or getattr(interface,"native_failed_gate",False))
                            recalibrate=unresolved and not getattr(interface,"multilevel_attempted",False)
                            if levels>=2 and result is None and not recalibrate:
                                result = correct_last_mlp(model,optimizer,profile_records,physics,interface,
                                                          scale,acceptance,joint_controls)
                            if result is None and protected and not getattr(interface,"multilevel_attempted",False):
                                from modela_multilevel import expand_mesh_basis
                                interface.multilevel_attempted=True
                                for proposed in range(max(2,levels),len(model.blocks)+1):
                                    result=expand_mesh_basis(model,optimizer,profile_records,physics,interface,
                                                             scale,acceptance,joint_controls,proposed)
                                    if result is not None:
                                        break
                                if result is None:
                                    depth=len(model.blocks)
                                    width=model.blocks[-1].ln_mlp1[1].layers[0].out_features
                                    for count in (width//2,3*width//4,width):
                                        result=expand_mesh_basis(model,optimizer,profile_records,physics,interface,
                                            scale,acceptance,joint_controls,depth,spatial_increment=True,units=count)
                                        if result is not None:
                                            break
                            if result is not None and "spatial_units" in result:
                                interface.spatial_units=result["spatial_units"]
                            if result is None and (levels==1 or recalibrate):
                                result = correct_last_mlp(model,optimizer,profile_records,physics,interface,
                                                          scale,acceptance,joint_controls)
                            if result is None:
                                result = balance_history(model,optimizer,profile_records,physics,interface,
                                                         scale,acceptance,joint_controls)
                            if result is None:
                                result = profiled_body_step(model, optimizer, profile_records, profile_gradient,
                                    physics, interface, scale, acceptance, joint_controls, first_step_learning_rates)
                            if result is not None:
                                fraction,change = result["fraction"],result["change"]
                                interface.expanded_basis = None
                                interface.full_feature_data_floor = None
                                interface.fixed_feature_data_floor = None
                                interface.profiled_body_updates += 1
                                interface.feature_steps += 1
                                interface.last_profiled_body_lr = interface.feature_last_lr = result["lr"]
                                interface.expanded_head_rank = result["rank"]
                            elif max(interface.full_feature_data_floor) > acceptance.data_rmse:
                                fraction,change = correct_single_head(model,predict,ctx,target,scale,physics,
                                    acceptance,interface,check_reachability=False)
                        interface.last_expanded_fraction = fraction
                        if fraction:
                            interface.feature_mode = "expanded_head"
                            interface.expanded_head_updates += 1
                            interface.joint_last_change = change
                            head = model.blocks[-1].ln_mlp2[-1]
                            optimizer.state.pop(head.weight, None)
                            optimizer.state.pop(head.bias, None)
                            cursor.updates, cursor.schedule = updates+1, next_schedule
                            cursor.checkpointable = True
                            continue
                        interface.expanded_basis = None
                        if interface.feature_mode == "expanded_head":
                            interface.feature_mode = "joint_stationary"

                        def full_objective():
                            _, field, mse, terms = _loss_terms(model, ctx, step.normalization, history,
                                                               target, mask, scale, physics)
                            return (mse.mean() + terms.loss + terms.boundary_loss
                                    + interface.coefficient * interface.relative_mse(field)
                                    + violation_penalty(mse, terms, physics, acceptance))

                        cursor.checkpointable = False
                        try:
                            update_features(model, optimizer, interface, full_objective, predict, target, scale,
                                            acceptance.data_rmse, first_step_learning_rates[1])
                        except StepNotAccepted:
                            cursor.checkpointable = True
                            if not (getattr(interface, "joint_feasibility_at_handoff", False)
                                    and getattr(model, "modela_mesh_conditioned", False)):
                                raise
                            from modela_constrained_readout import FieldRecord
                            from modela_multilevel import restore_stalled_single

                            def residual_records():
                                return [FieldRecord(index, ctx, target, predict()[1])]

                            result = restore_stalled_single(model, optimizer, residual_records, physics,
                                                             interface, scale, acceptance, joint_controls)
                            if result is None:
                                raise
                            interface.expanded_basis = None
                            interface.full_feature_data_floor = interface.fixed_feature_data_floor = None
                            interface.native_failed_gate = False
                            interface.feature_mode = "expanded_head"
                            interface.joint_last_change = result["change"]
                            if result.get("bias_updated"):
                                interface.last_bias_recovery_at = updates + 1
                            elif result.get("recurrent_updated"):
                                interface.last_recurrent_recovery_at = updates + 1
                            else:
                                interface.spatial_units = result["spatial_units"]
                                interface.expanded_head_rank = result["rank"]
                                interface.expanded_head_updates += 1
                            print(f"Recovered step {index} with {result['recovery']}", flush=True)
                        cursor.updates, cursor.schedule = updates + 1, next_schedule
                        cursor.checkpointable = True
                        continue
                    if interface.fixed_feature_data_floor is None:
                        from modela_data_readout import single_direction
                        _, interface.fixed_feature_data_floor = single_direction(
                            model, predict, target, scale, torch.ones_like(scale)/len(scale))
                if interface.joint_optimizer is None:
                    from modela_joint_readout import JointFEMReadout
                    interface.joint_optimizer = JointFEMReadout(
                        interface, model, lambda: _predict(model, ctx, step.normalization, history, physics.project),
                        target, scale, physics, ctx, joint_controls, interface.joint_saved)
                    interface.joint_saved = None
                    head = interface.joint_optimizer.ref.head
                    optimizer.state.pop(head.weight, None)
                    optimizer.state.pop(head.bias, None)
                use_common = (joint_controls["common"] == "always" or
                              (joint_controls["common"] == "accepted" and interface.first_joint_pass is not None))
                cursor.checkpointable = False
                interface.joint_last_change = interface.joint_optimizer.update(weights, common=use_common)
                if transfer:
                    interface.head_previous_loss = joint_value
                    if not good and max(interface.fixed_feature_data_floor) > acceptance.data_rmse:
                        interface.feature_mode = "data_floor"
                        interface.feature_realign = True
                        interface.feature_trial_fraction = 1.
                        interface.head_previous_loss = None
                        interface.joint_optimizer = interface.joint_saved = None
                cursor.updates, cursor.schedule = updates + 1, next_schedule
                cursor.checkpointable = True
                continue
            if interface is not None and not interface_active and rms.max().item() <= interface.activate_rmse:
                interface.fit_readout(model, lambda: _predict(model, ctx, step.normalization, history,
                                      getattr(physics, "project", None)), target, scale)
                interface.activated_at = updates + 1
                cursor.updates, cursor.schedule = updates + 1, next_schedule
                print(f"FEM interface readout fitted at update {updates + 1}", flush=True)
                continue
            if interface_active and interface.refine_at is not None and updates >= interface.refine_at:
                if interface.refiner is None:
                    from modela_interface_refine import FEMReadoutRefinement
                    interface.refiner = FEMReadoutRefinement(
                        interface, model, lambda: _predict(model, ctx, step.normalization, history,
                        getattr(physics, "project", None)), target, scale, physics, ctx, interface.precision_origin)
                    interface.precision_origin = tuple(t.detach().cpu() for t in interface.refiner.origin)
                    optimizer.state.pop(interface.refiner.head.weight, None)
                    optimizer.state.pop(interface.refiner.head.bias, None)
                    print(f"Refining linear readout on CUDA after update {updates}", flush=True)
                cursor.checkpointable = False
                interface.refiner.update(next_schedule.weights(acceptance))
                cursor.updates, cursor.schedule = updates + 1, next_schedule
                cursor.checkpointable = True
                continue
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if next_schedule is not None:
                weights = next_schedule.weights(acceptance)
            with torch.enable_grad():
                output, pred, loss, _, term = _objective(
                    model, ctx, step.normalization, history, target,
                    mask, scale, physics, *weights, data_weights=data_weights,
                )
                if interface_active and supervise_current:
                    loss = loss + interface.coefficient * interface.relative_mse(pred)
                loss.backward()
            cursor.checkpointable = False
            if not transfer or interface_active:
                optimizer.step()
            else:
                model.eval()

                def trial_loss():
                    _, field = _predict(model, ctx, step.normalization, history, physics.project)
                    mse = ((field[:, mask, :] - target) / scale).square().mean(dim=(0, 1))
                    return data_objective(mse, data_weights).item()

                baseline = data_objective(channel_mse, data_weights).item()
                def fit_data_head(minimum_norm=False):
                    from modela_data_readout import single_direction, try_data_readout, minimum_norm_data_direction
                    predict = lambda: _predict(model, ctx, step.normalization, history, physics.project)
                    shares = torch.ones_like(scale)/len(scale) if data_weights is None else data_weights
                    head = model.blocks[-1].ln_mlp2[-1]
                    if getattr(model,"modela_mesh_conditioned",False):
                        from modela_mesh_features import fit_mesh_data
                        fraction,floor = fit_mesh_data(model,predict,target,scale,shares,interface.activate_rmse)
                        if fraction:
                            from modela_multilevel import contributing_layers
                            for layer in contributing_layers(model):
                                optimizer.state.pop(layer.weight,None)
                                optimizer.state.pop(layer.bias,None)
                    else:
                        if minimum_norm:
                            direction, floor = minimum_norm_data_direction(model,predict,target,scale,interface.activate_rmse)
                        else:
                            direction, floor = single_direction(model,predict,target,scale,shares)
                        fraction = try_data_readout(head,direction,baseline,trial_loss)
                    if fraction:
                        optimizer.state.pop(head.weight, None)
                        optimizer.state.pop(head.bias, None)
                        interface.data_momentum_pending = True
                        interface.data_trial_fraction = 1.
                        interface.data_last_lr = 0.
                        interface.data_readout_updates += 1
                        interface.last_data_readout_fraction = fraction
                        if getattr(model,"modela_mesh_conditioned",False):
                            interface.mesh_data_floor=floor
                            # 数据更新使用多个前馈特征。交接后的首次阻尼更新只用四场输出头。
                            interface.fixed_feature_data_floor=None
                        else:
                            interface.fixed_feature_data_floor=floor
                    return bool(fraction)

                low_resolution = math.sqrt(torch.finfo(step.forcing.dtype).eps)
                tiny_readout = 0. < interface.last_data_readout_fraction <= low_resolution
                fitted = False
                if (tiny_readout and getattr(interface,"joint_feasibility_at_handoff",False)
                        and getattr(model,"modela_mesh_conditioned",False) and rms.max().item()>interface.activate_rmse):
                    from modela_multilevel import expand_mesh_basis
                    from modela_constrained_readout import FieldRecord
                    def data_records():
                        field=_predict(model,ctx,step.normalization,history,physics.project)[1]
                        return [FieldRecord(index,ctx,target,field,joint=False)]
                    attempts=set(getattr(interface,"data_geometry_trials",()))
                    width=model.blocks[-1].ln_mlp1[1].layers[0].out_features
                    depth=len(model.blocks)
                    shares=torch.ones_like(scale)/len(scale) if data_weights is None else data_weights
                    for layers,units in ((max(2,depth-1),width//2),(depth,width//2),(depth,width)):
                        if (layers,units) in attempts:
                            continue
                        attempts.add((layers,units))
                        trial=expand_mesh_basis(model,optimizer,data_records,physics,interface,scale,acceptance,
                                                joint_controls,layers,spatial_increment=True,units=units,
                                                data_handoff=interface.activate_rmse,data_shares=shares)
                        if trial is not None:
                            interface.last_data_readout_fraction=trial["fraction"]
                            interface.mesh_data_floor=trial["floor"]
                            interface.data_readout_updates+=1
                            interface.data_trial_fraction=1.
                            interface.data_last_lr=0.
                            interface.data_momentum_pending=True
                            fitted=True
                            break
                    interface.data_geometry_trials=sorted(attempts)
                if not fitted:
                    interface.last_data_readout_fraction = 0.
                precision_limited = interface.data_trial_fraction <= low_resolution
                transfer_gap = index>1 and interface.data_readout_updates == 0 and rms.max().item()>interface.activate_rmse
                fitted = fitted or (transfer_gap and fit_data_head(minimum_norm=True)) or (precision_limited and fit_data_head())
                if not fitted:
                    try:
                        fraction, next_fraction, rejected, aligned = guarded_adam_step(
                            optimizer, trial_loss, baseline, interface.data_trial_fraction,
                            realign=interface.data_momentum_pending)
                    except StepNotAccepted:
                        if precision_limited or not fit_data_head():
                            cursor.checkpointable = True
                            raise
                    else:
                        interface.data_momentum_pending = False
                        interface.data_trial_fraction = next_fraction
                        interface.data_last_lr = first_step_learning_rates[0] * fraction
                        interface.data_backtracks = rejected
                        interface.data_last_realign = aligned
                        interface.fixed_feature_data_floor = None
                        interface.mesh_data_floor = None
            cursor.updates, cursor.schedule = updates + 1, next_schedule
            cursor.checkpointable = True
            del output, pred, loss, term


def fit_dataset(model, optimizer, data: SplitData, initial: Tensor, indices: Iterable[int],
                acceptance: Acceptance, *, physics=None, node_mask=None, data_scale=None,
                include_time: bool = False,
                on_progress: Callable[[StepProgress], None] | None = None,
                cursor: TrainingCursor | None = None,
                initial_forcing: Tensor | None = None,
                first_step_learning_rates: tuple[float, float] | None = None,
                first_step_interface=None) -> Iterator[AcceptedStep]:
    """从拆分文件逐步训练。initial 是首个指定时步之前的物理状态。"""
    return fit_steps(model, optimizer, initial, data.coordinates,
                     data.training_steps(indices, include_time=include_time), acceptance,
                     physics=physics, node_mask=node_mask, data_scale=data_scale,
                     on_progress=on_progress, cursor=cursor, initial_forcing=initial_forcing,
                     first_step_learning_rates=first_step_learning_rates, first_step_interface=first_step_interface)


def rollout_steps(
    model: nn.Module, initial: Tensor, embedding: Tensor,
    inputs: Iterable[tuple[int, Tensor, Tensor | None]], *,
    normalization: ConductorNormalization | None = None,
    initial_scaled: Tensor | None = None,
    project=None,
    initial_forcing: Tensor | None = None,
) -> Iterator[tuple[int, Tensor]]:
    """按时间顺序对无标签输入做滚动预测，每步只执行一次前向。"""
    if initial_scaled is not None and normalization is None:
        raise ValueError("归一化初态需要对应的归一化配置")
    previous = initial.detach().clone()
    previous_forcing = initial_forcing
    previous_scaled = None if initial_scaled is None else initial_scaled.detach().clone()
    for index, forcing, time in inputs:
        model.eval()
        with torch.no_grad():
            ctx = StepContext(index, previous, forcing, embedding, time, previous_forcing=previous_forcing)
            output, field = _predict(model, ctx, normalization, previous_scaled, project)
            previous = field.detach()
            previous_forcing = forcing
            previous_scaled = None if normalization is None else output.detach()
        yield index, previous.clone()


def save_accepted(folder: Path, result: AcceptedStep, model, optimizer) -> Path:
    """在推进下一步前调用。通过临时文件发布，保留该步场和对应的训练状态。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"step_{result.index:05d}.pt"
    with NamedTemporaryFile(dir=folder, prefix=".step_", suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(dict(step=result.index, updates=result.updates, field=result.field.cpu(),
                        normalized_field=None if result.normalized_field is None else result.normalized_field.cpu(),
                        data_rmse=result.data_rmse, physics_metric=result.physics_metric,
                        normalization=asdict(result.normalization) if result.normalization else None,
                        residual_scale=result.residual_scale,
                        model=model.state_dict(), optimizer=optimizer.state_dict()), temporary)
        # 使用独立运行目录；原子硬链接会在文件名已存在时失败，避免覆盖其他训练结果。
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _write_metrics(path: Path, records: list[dict]):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _save_demo_history(folder: Path, history: list[StepProgress]):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    folder.mkdir(parents=True, exist_ok=True)
    _write_metrics(folder / "train_history.csv", [asdict(row) for row in history])
    by_step = {}
    for row in history:
        by_step.setdefault(row.index, []).append(row)
    _write_metrics(folder / "train_step_summary.csv", [asdict(rows[-1]) for rows in by_step.values()])

    curves = (("total_loss", "Unweighted total"), ("data_loss", "Data"), ("physics_loss", "Physics"))
    for index, rows in by_step.items():
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for name, label in curves:
            ax.plot([row.updates for row in rows], [getattr(row, name) for row in rows], label=label)
        ax.set(xlabel="Parameter updates", ylabel="Loss", title=f"Time step {index}", yscale="log")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        fig.savefig(folder / f"loss_step_{index:05d}.png", dpi=150)
        plt.close(fig)

    span = [index + 0.85 * row.updates / max(1, rows[-1].updates)
            for index, rows in by_step.items() for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for name, label in curves:
        ax.plot(span, [getattr(row, name) for row in history], label=label)
    ax.scatter(list(by_step), [rows[0].total_loss for rows in by_step.values()],
               color="black", s=15, label="Initial unweighted total")
    ax.set(xlabel="Time step (updates within each interval)", ylabel="Loss", yscale="log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    fig.savefig(folder / "loss_all_steps.png", dpi=150)
    plt.close(fig)


def demo(output: Path | None = None, *, log_every: int = 50):
    """CPU 合成算例，先训练三个时步，再冻结权重滚动预测三个时步。"""
    if log_every < 1:
        raise ValueError("log_every 须为正整数")
    torch.manual_seed(37)
    torch.set_num_threads(1)
    coords = torch.linspace(-1, 1, 12).reshape(1, 12, 1)
    initial = torch.zeros_like(coords)
    reference = initial
    steps = []
    for amplitude in (0.16, -0.11, 0.22):
        forcing = amplitude * (1 + 0.2 * coords)
        reference = reference + forcing
        steps.append(TrainingStep(forcing, reference))
    model = build_transolver(1, 1, 1, n_layers=1, n_hidden=24, n_head=2, slice_num=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    gate = Acceptance(data_rmse=0.025, max_updates=300, physics_tolerance=0.02)
    history = []

    def report(row: StepProgress):
        history.append(row)
        if row.status != "training" or row.updates % log_every == 0:
            print(f"train step={row.index} updates={row.updates} status={row.status} "
                  f"raw_total={row.total_loss:.5e} data={row.data_loss:.5e} "
                  f"physics={row.physics_loss:.5e} data_RMSE={row.data_rmse}", flush=True)

    try:
        for result in fit_steps(model, optimizer, initial, coords, steps, gate,
                                physics=demo_mean_balance, on_progress=report):
            if output is not None:
                save_accepted(output, result, model, optimizer)
    finally:
        if output is not None and history:
            _save_demo_history(output, history)

    future = [(index, amplitude * (1 + 0.2 * coords), None)
              for index, amplitude in enumerate((0.06, -0.08, 0.14), start=len(steps) + 1)]
    metrics = []
    for (index, prediction), (_, forcing, _) in zip(
        rollout_steps(model, result.field, coords, future), future, strict=True
    ):
        reference = reference + forcing
        error = prediction - reference
        rmse = error.square().mean().sqrt().item()
        worst = error.abs().amax().item()
        metrics.append({"index": index, "forward_calls": 1, "rmse": rmse, "max_abs_error": worst})
        print(f"test step={index} forwards=1 RMSE={rmse:.5e} max_abs={worst:.5e}", flush=True)
    if output is not None:
        _write_metrics(output / "test_metrics.csv", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="运行合成训练和冻结权重滚动测试")
    parser.add_argument("--output", type=Path, help="可选，将合成权重、日志和曲线保存到新目录")
    parser.add_argument("--log-every", type=int, default=50, help="合成训练控制台输出的更新间隔")
    args = parser.parse_args()
    if args.demo:
        demo(args.output, log_every=args.log_every)
    else:
        parser.print_help()

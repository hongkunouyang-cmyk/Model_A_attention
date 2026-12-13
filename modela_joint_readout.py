"""首步固定主干后，在原网络输出层上联合优化场、弱式、软边界和界面电流。"""

import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from modela_interface_refine import FEMReadoutRefinement


def read_controls(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    expected = {"damping", "relax", "edge_weight", "common", "after_accept", "minimum_updates"}
    if set(data) != expected:
        raise ValueError(f"联合精修配置的字段应为 {sorted(expected)}")
    if any(not math.isfinite(data[k]) or data[k] <= 0 for k in ("damping", "relax", "edge_weight")):
        raise ValueError("阻尼、松弛系数和周边权重必须为有限正值")
    if data["relax"] > 1 or data["common"] not in ("off", "accepted", "always"):
        raise ValueError("松弛系数应不大于 1，共同下降应为 off、accepted 或 always")
    if any(type(data[k]) is not int or data[k] < 0 for k in ("after_accept", "minimum_updates")):
        raise ValueError("已通过后的更新数与最少更新数应为非负整数")
    return data


class PreciseLinear(torch.nn.Linear):
    def forward(self, features):
        result = torch.nn.functional.linear(features.double(), self.weight, self.bias)
        return result.to(features.dtype)


class PreciseTailNorm(torch.nn.LayerNorm):
    def forward(self, values):
        return torch.nn.functional.layer_norm(values.double(), self.normalized_shape, self.weight, self.bias, self.eps)


class PreciseGeometryInput(torch.nn.Linear):
    def forward(self, features):
        if (not torch.is_grad_enabled() or not self.weight.requires_grad) and not torch.is_inference(self.weight):
            version = self.weight._version
            if getattr(self, "geometry_weight_version", None) != version:
                self.geometry_columns_only = not bool(torch.count_nonzero(self.weight[:,11:]).item())
                self.geometry_weight_version = version
            if self.geometry_columns_only:
                return torch.nn.functional.linear(features[...,:11], self.weight[:,:11], self.bias)
        return torch.nn.functional.linear(features, self.weight, self.bias)


class PrecisePhysicalOutput(torch.nn.Linear):
    def forward(self, values):
        return torch.nn.functional.linear(values.double(), self.weight, self.bias).to(self.modela_output_dtype)


def set_linear_precision(model, mode):
    if mode not in ("native", "head", "last_hidden_and_head", "mesh_tail", "mesh_recurrence"):
        raise ValueError(f"未知的线性层精度设置 {mode}")
    existing = getattr(model, "modela_linear_precision", "native")
    if existing == "mesh_recurrence":
        return
    if mode == "mesh_recurrence":
        set_linear_precision(model,"mesh_tail")
        output_dtype = model.preprocess.layers[0].weight.dtype
        for index,block in enumerate(model.blocks):
            norm = block.ln_mlp1[0]
            first, last = block.ln_mlp1[1].layers[0], block.ln_mlp1[1].layers[-1]
            norm.__class__ = PreciseTailNorm
            norm.double()
            if index < len(model.blocks)-1:
                first.__class__ = PreciseGeometryInput
            first.double()
            last.__class__ = PrecisePhysicalOutput
            last.double()
            last.modela_output_dtype = output_dtype
        model.modela_linear_precision = mode
        return
    if existing == "mesh_tail" or (mode == "head" and existing == "last_hidden_and_head"):
        return
    if mode == "mesh_tail":
        block = model.blocks[-1]
        last, norm, head = block.ln_mlp1[1].layers[-1], block.ln_mlp2[0], block.ln_mlp2[-1]
        for layer, implementation in ((last, PreciseLinear), (norm, PreciseTailNorm), (head, PrecisePhysicalOutput)):
            layer.__class__ = implementation
            layer.double()
        head.modela_output_dtype = model.preprocess.layers[0].weight.dtype
    elif mode != "native":
        block = model.blocks[-1]
        layers = [block.ln_mlp2[-1]]
        if mode == "last_hidden_and_head":
            layers.append(block.ln_mlp1[1].layers[-1])
        for layer in layers:
            layer.__class__ = PreciseLinear
            layer.double()
    model.modela_linear_precision = mode


def _minimum_norm_weights(gram):
    """四个梯度的小型单纯形问题，枚举至多 15 个非空面。"""
    size = len(gram)
    best_score, best = np.inf, None
    for count in range(1, size + 1):
        for subset in itertools.combinations(range(size), count):
            indices = np.asarray(subset)
            face = gram[np.ix_(indices, indices)]
            try:
                weights = np.linalg.solve(face + 1e-14 * np.eye(count), np.ones(count))
            except np.linalg.LinAlgError:
                continue
            if weights.sum() <= 0:
                continue
            weights /= weights.sum()
            if weights.min() < -1e-11:
                continue
            weights = np.maximum(weights, 0)
            weights /= weights.sum()
            score = weights @ face @ weights
            if score < best_score:
                best_score = score
                best = np.zeros(size)
                best[indices] = weights
    if best is None:
        raise FloatingPointError("共同下降方向的 Gram 矩阵无效")
    return best


class JointFEMReadout:
    matrix_fields = ("transform", "origin_full", "data_h", "data_rhs", "pde_h", "pde_rhs", "bc_h", "bc_rhs")

    def __init__(self, interface, model, predict, target, scale, physics, ctx, controls, saved=None):
        set_linear_precision(model, "head")
        origin = saved["origin"] if saved is not None else None
        head = model.blocks[-1].ln_mlp2[-1]
        device = head.weight.device
        if saved is not None and "basis" in saved:
            # 冻结特征的谱分解和弱式矩阵只在首次交接时组装。续训保留原有基向量及分解。
            self.ref = SimpleNamespace(head=head, origin=tuple(v.to(device) for v in origin),
                                       **{k: v.to(device) for k, v in saved["basis"].items()})
        else:
            self.ref = FEMReadoutRefinement(interface, model, predict, target, scale, physics, ctx, origin)
        ref = self.ref
        self.z = torch.zeros_like(ref.data_rhs) if saved is None else saved["z"].to(ref.data_rhs)
        self.penalty = ref.transform.square().sum(0).repeat(4) * controls["damping"]
        self.relax = controls["relax"]
        self.last_weights = None
        self.interface, self.scale, self.target = interface, scale, target
        self.component_h = self.component_rhs = None
        if saved is not None and "factorization" in saved:
            self.last_weights = tuple(saved["weights"])
            self.h, self.rhs, self.chol = (v.to(device) for v in saved["factorization"])
            if "components" in saved:
                self.component_h, self.component_rhs = (v.to(device) for v in saved["components"])
        features = []
        hook = ref.head.register_forward_pre_hook(lambda _, args: features.append(args[0].detach()))
        try:
            with torch.no_grad():
                predict()
        finally:
            hook.remove()
        self.features = features[0]

    @torch.no_grad()
    def field(self, normalization, physics):
        output = self.ref.head(self.features)
        field = physics.project(normalization.decode_prediction(output))
        return field / self.scale, field

    def state(self):
        result = {"origin": tuple(x.detach().cpu() for x in self.ref.origin), "z": self.z.detach().cpu(),
                  "basis": {k: getattr(self.ref, k).detach().cpu() for k in self.matrix_fields}}
        if self.last_weights is not None:
            result.update(weights=self.last_weights,
                          factorization=tuple(v.detach().cpu() for v in (self.h, self.rhs, self.chol)))
        if self.component_h is not None:
            result["components"] = tuple(v.detach().cpu() for v in (self.component_h, self.component_rhs))
        return result

    @torch.no_grad()
    def _prepare_components(self):
        ref, interface = self.ref, self.interface
        features = self.features[0].double()
        features = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
        u = features @ ref.transform
        n, width = u.shape
        initial = features @ ref.origin_full.T
        gap = self.target[0].double() / self.scale.double() - initial
        gram = u.T @ u / n
        local = u[interface.nodes]
        mass = -torch.einsum("ce,cer->cr", interface.mass_dt, local)
        grad = -torch.einsum("cei,cer->cir", interface.gradient, local)
        operator = u.new_zeros((len(local), 3, 4, width))
        for axis in range(3):
            operator[:, axis, axis] = mass * self.scale[axis]
        operator[:, :, 3] = grad * self.scale[3]
        operator = operator.reshape(-1, 4 * width) / interface.energy.sqrt()
        physical = (initial * self.scale).unsqueeze(0)
        j_gap = interface.vector(interface.target - physical[0, interface.nodes]).reshape(-1) / interface.energy.sqrt()
        coefficient = 4 * interface.coefficient / len(j_gap)
        self.component_h = torch.stack((torch.block_diag(gram, gram, gram, gram), ref.pde_h, ref.bc_h,
                                        coefficient * (operator.T @ operator)))
        self.component_rhs = torch.stack(((gap.T @ u / n).reshape(-1), ref.pde_rhs, ref.bc_rhs,
                                          coefficient * (operator.T @ j_gap)))

    @torch.no_grad()
    def _common_direction(self, ordinary):
        if self.component_h is None:
            self._prepare_components()
        h = self.component_h
        residual = self.component_rhs - torch.einsum("kij,j->ki", h, self.z)
        gain = residual @ ordinary
        curvature = torch.einsum("i,kij,j->k", ordinary, h, ordinary)
        if torch.all(gain >= curvature).item():
            return ordinary
        inverse = torch.cholesky_solve(residual.T.contiguous(), self.chol)
        scale = (residual * inverse.T).sum(1).clamp_min(1e-60).sqrt()
        gram = ((residual @ inverse) / (scale[:, None] * scale[None, :])).cpu().numpy()
        weights = _minimum_norm_weights((gram + gram.T) * 0.5)
        direction = inverse @ (scale.new_tensor(weights) / scale)
        gain = residual @ direction
        curvature = torch.einsum("i,kij,j->k", direction, h, direction).clamp_min(1e-50)
        penalty = (self.penalty * direction.square()).sum()
        joint = ((self.rhs - self.h @ self.z) @ direction) / ((direction @ (self.h @ direction)) + penalty).clamp_min(1e-50)
        step = torch.min(torch.cat((gain / curvature, joint.reshape(1)))).item()
        if not np.isfinite(step) or step <= 0:
            raise FloatingPointError("已无法找到四项的共同下降步")
        return direction * step

    @torch.no_grad()
    def update(self, weights, common):
        ref = self.ref
        if weights != self.last_weights:
            pde, bc = weights
            self.h = ref.data_h + pde * ref.pde_h + bc * ref.bc_h
            self.rhs = ref.data_rhs + pde * ref.pde_rhs + bc * ref.bc_rhs
            damped = self.h.clone()
            damped.diagonal().add_(self.penalty)
            self.chol = torch.linalg.cholesky((damped + damped.T) * 0.5)
            self.last_weights = weights
        gradient = self.rhs - self.h @ self.z
        direction = torch.cholesky_solve(gradient[:, None], self.chol).flatten()
        if common:
            direction = self._common_direction(direction)
        self.z += self.relax * direction
        head = ref.origin_full + self.z.reshape(4, -1) @ ref.transform.T
        change = ((head[:, :-1] - ref.head.weight).square().sum() +
                  (head[:, -1] - ref.head.bias).square().sum()).sqrt().item()
        if not np.isfinite(change) or change <= 0:
            raise FloatingPointError("联合精修未产生有效参数更新")
        ref.head.weight.copy_(head[:, :-1])
        ref.head.bias.copy_(head[:, -1])
        return change

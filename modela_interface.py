"""静止触头首步的可微有限元界面电流观测，输入为网络的四个物理场。"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.sparse import issparse
import torch


class Step1InterfaceCurrent:
    """在铝侧六面体中心用有限元原算子比较有符号的三个电流分量。"""

    def __init__(self, operator_path, data, dt, coefficient, activate_rmse):
        path = Path(operator_path)
        op = loadmat(path, squeeze_me=True, variable_names=[
            "mesh_ids", "mass", "gradient_x", "gradient_y", "gradient_z"])
        mesh_ids = np.asarray(op["mesh_ids"], dtype=np.int64).reshape(-1)
        if not np.array_equal(np.sort(mesh_ids), data.global_ids):
            raise ValueError("界面算子的导体节点与训练网格不一致")
        mass = op["mass"].tocsr()
        mass.eliminate_zeros()
        mass.sort_indices()
        if mass.shape != (200, len(mesh_ids)) or not np.all(np.diff(mass.indptr) == 8):
            raise ValueError("该算子需要铝侧界面的 200 个八节点六面体")
        columns = mass.indices.reshape(-1, 8)
        rows = np.arange(mass.shape[0])[:, None]
        gradients = [op["gradient_" + axis].tocsr() for axis in "xyz"]
        for matrix in gradients:
            coo = matrix.tocoo()
            if matrix.shape != mass.shape or np.any(
                    np.asarray(mass[coo.row, coo.col]).reshape(-1)[coo.data != 0] == 0):
                raise ValueError("电势梯度与矢势质量矩阵的单元邻接关系不一致")
        sampled = [m[rows, columns] for m in gradients]
        grad_values = np.stack([a.toarray() if issparse(a) else np.asarray(a) for a in sampled], axis=-1)
        nodes = np.searchsorted(data.global_ids, mesh_ids[columns])
        xyz = data.coordinates.detach().cpu().numpy().reshape(-1, 3)
        centers = xyz[nodes].mean(axis=1)
        iy = np.unique(np.round(centers[:, 1], 7), return_inverse=True)[1]
        iz = np.unique(np.round(centers[:, 2], 7), return_inverse=True)[1]
        selected = (iy + 2 * iz) % 5 != 1
        if selected.sum() != 160 or len(np.unique(np.stack((iy, iz), axis=1), axis=0)) != 200:
            raise ValueError("界面单元几何排列与固定的空间留出规则不一致")
        device = data.coordinates.device
        self.all_node_array = nodes
        self.centers = centers
        self.fit_mask = torch.as_tensor(selected, device=device)
        self.all_nodes = torch.as_tensor(nodes, device=device)
        self.all_mass_dt = torch.as_tensor(mass.data.reshape(-1, 8) / dt, device=device)
        self.all_gradient = torch.as_tensor(grad_values.copy(), device=device)
        self.nodes = torch.as_tensor(nodes[selected], device=device)
        self.mass_dt = torch.as_tensor(mass.data.reshape(-1, 8)[selected] / dt, device=device)
        self.gradient = torch.as_tensor(grad_values[selected].copy(), device=device)
        target_path = data.folder / "targets" / "1dt.mat"
        mat = loadmat(target_path, squeeze_me=True)
        if (int(mat["step_index"]) != 1 or abs(float(mat["time_s"]) - dt) > 1e-12
                or not np.array_equal(mat["global_node_ids"], data.global_ids)
                or mat["target"].shape != (len(mesh_ids), 4)):
            raise ValueError("界面电流监督需要同网格第 1 步的物理场标签")
        label = torch.as_tensor(mat["target"], dtype=torch.float64, device=device)
        self.target = label[self.nodes]
        # 首步的上一时刻矢势为零；同一初态也会在预测与标签之差中严格抵消。
        self.energy = self.vector(self.target).square().mean()
        if not torch.isfinite(self.energy) or self.energy <= 0:
            raise ValueError("首步界面电流参考能量无效")
        self.coefficient = float(coefficient)
        self.activate_rmse = float(activate_rmse)
        self.activated_at = None
        self.refine_at = None
        self.refiner = None
        self.precision_origin = None
        self.metadata = dict(
            weight=self.coefficient, fit_cells=int(selected.sum()), excluded_cells=int((~selected).sum()),
            fit_cell_indices=np.flatnonzero(selected).tolist(), operator_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            target_sha256=hashlib.sha256(target_path.read_bytes()).hexdigest(),
            vector_component_rms_A_m2=self.energy.sqrt().item(),
            target="first-step supervised Ax,Ay,Az,phi; zero initial A", normalization="fit-cell vector energy",
            activate_data_rmse=self.activate_rmse, readout_relative_singular_cutoff=1e-5,
            readout_ridge=1e-10,
        )

    def vector(self, local):
        return -((self.mass_dt[..., None] * local[..., :3]).sum(dim=1)
                 + (self.gradient * local[..., 3:4]).sum(dim=1))

    def configure_joint(self, data, controls):
        self.joint_controls = controls
        self.joint_optimizer = None
        self.joint_saved = None
        self.first_joint_pass = None
        self.joint_last_change = 0.
        self.original_energy = self.energy
        centers = data.coordinates.reshape(-1, 3)[self.nodes].mean(1)
        iy, iz = (torch.round(centers[:, k] * 1e6) for k in (1, 2))
        edge = (iy == iy.min()) | (iy == iy.max()) | (iz == iz.min()) | (iz == iz.max())
        factor = centers.new_tensor(controls["edge_weight"], dtype=torch.float64)
        self.edge_root_weight = torch.where(edge, factor, 1.).sqrt()
        self.mass_dt = self.mass_dt * self.edge_root_weight[:, None]
        self.gradient = self.gradient * self.edge_root_weight[:, None, None]
        self.energy = self.vector(self.target).square().mean()
        self.metadata.update(geometric_edge_weight=controls["edge_weight"],
                             edge_fit_cells=int(edge.sum().item()),
                             vector_component_rms_A_m2=self.energy.sqrt().item())

    def unweighted_relative_mse(self, prediction):
        local = prediction[0, self.nodes].double() - self.target
        vector = self.vector(local) / self.edge_root_weight[:, None]
        return vector.square().mean() / self.original_energy

    def relative_mse(self, prediction):
        # 先在双精度下取场差再作用线性算子，避免分别计算两组大电流后再相减。
        difference = prediction[0, self.nodes].double() - self.target
        return self.vector(difference).square().mean() / self.energy

    @torch.no_grad()
    def readout_system(self, model, predict, target, scale, cutoff, ridge):
        """在当前网络特征上组装场数据与界面电流的线性最小二乘问题。"""
        head = model.blocks[-1].ln_mlp2[-1]
        features = []
        handle = head.register_forward_pre_hook(lambda module, args: features.append(args[0].detach()))
        try:
            _, prediction = predict()
        finally:
            handle.remove()
        h = features[0][0].double()
        h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
        n = h.shape[0]
        eig, axes = torch.linalg.eigh(h.T @ h / n)
        keep = eig > eig[-1] * cutoff ** 2
        eig = eig[keep]
        transform = axes[:, keep] / eig.sqrt()
        u = h @ transform
        field_gap = (target[0].double() - prediction[0].double()) / scale.double()
        ud = u[self.nodes]
        mass = -torch.einsum("ce,cer->cr", self.mass_dt, ud)
        grad = -torch.einsum("cei,cer->cir", self.gradient, ud)
        k = len(eig)
        obs = u.new_zeros((len(ud), 3, 4, k))
        for axis in range(3):
            obs[:, axis, axis] = mass * scale[axis]
        obs[:, :, 3] = grad * scale[3]
        obs = obs.reshape(-1, 4 * k) / self.energy.sqrt()
        j_gap = self.vector(self.target - prediction[0, self.nodes].double()).reshape(-1) / self.energy.sqrt()
        weight = 4 * self.coefficient / len(j_gap)
        lhs = weight * (obs.T @ obs)
        lhs.diagonal().add_((1 + ridge / eig).repeat(4))
        rhs = (field_gap.T @ u / n).reshape(-1) + weight * (obs.T @ j_gap)
        return head, prediction.detach(), transform, u, lhs, rhs

    @torch.no_grad()
    def fit_readout(self, model, predict, target, scale):
        """对原网络的最后一个线性层作一次有限元加权最小二乘更新。"""
        head, prediction, transform, _, lhs, rhs = self.readout_system(
            model, predict, target, scale, self.metadata["readout_relative_singular_cutoff"],
            self.metadata["readout_ridge"])
        change = (transform @ torch.linalg.solve(lhs, rhs).reshape(4, -1).T).T
        if not torch.isfinite(change).all():
            raise FloatingPointError("界面读出层最小二乘更新无效")
        old_w, old_b = head.weight.clone(), head.bias.clone()
        before = ((target.double()-prediction.double())/scale.double()).square().mean() + self.coefficient * self.relative_mse(prediction)
        for fraction in (1., .5, .25, .125):
            head.weight.copy_(old_w + (fraction * change[:, :-1]).to(old_w))
            head.bias.copy_(old_b + (fraction * change[:, -1]).to(old_b))
            _, after = predict()
            error = ((target.double()-after.double())/scale.double()).square().mean()
            score = error + self.coefficient * self.relative_mse(after)
            if torch.isfinite(score) and score < before:
                return
        head.weight.copy_(old_w)
        head.bias.copy_(old_b)

"""Model A 静止触头的有符号三分量界面电流训练损失。"""
from copy import copy
from functools import lru_cache

import numpy as np
from scipy.io import loadmat
import torch

from modela_interface import Step1InterfaceCurrent


class TransientInterfaceCurrent(Step1InterfaceCurrent):
    """保留首步的 160/40 空间划分，在同一网格上使用各时步真正的矢势差分。"""

    def __init__(self, operator_path, data, dt, coefficient, activate_rmse, controls):
        super().__init__(operator_path, data, dt, coefficient, activate_rmse)
        self.data = data
        self.dt = dt
        self.configure_joint(data, controls)
        self.index = 1
        self.data_focus_at = None
        self.data_momentum_pending = False
        self.data_trial_fraction = 1.
        self.data_last_lr = 0.
        self.data_backtracks = 0
        self.data_last_realign = False
        self.data_readout_updates = 0
        self.last_data_readout_fraction = 0.
        self.fixed_feature_data_floor = None
        self.feature_mode = ""
        self.feature_trial_fraction = 1.
        self.feature_last_lr = 0.
        self.feature_backtracks = 0
        self.feature_steps = 0
        self.feature_realign = True
        self.head_previous_loss = None
        self.expanded_basis = None
        self.expanded_head_rank = 0
        self.expanded_head_updates = 0
        self.last_bias_recovery_at = -1
        self.last_recurrent_recovery_at = -1
        self.last_expanded_fraction = 0.
        self.full_feature_data_floor = None
        self.profiled_body_updates = 0
        self.last_profiled_body_lr = 0.

    @lru_cache(maxsize=64)
    def reference_nodes(self, index):
        if index == 0:
            return self.all_gradient.new_zeros((*self.all_nodes.shape, 4))
        path = self.data.folder / "targets" / f"{index}dt.mat"
        mat = loadmat(path, squeeze_me=True,
                      variable_names=["step_index", "time_s", "global_node_ids", "target"])
        if (int(mat["step_index"]) != index or not np.isclose(float(mat["time_s"]), index*self.dt, rtol=1e-8)
                or not np.array_equal(mat["global_node_ids"], self.data.global_ids)
                or mat["target"].shape != (len(self.data.global_ids), 4)):
            raise ValueError(f"{path} 与本步网格或时间不一致")
        local = mat["target"][self.all_node_array]
        if not np.isfinite(local).all():
            raise ValueError(f"第 {index} 步界面参考场无效")
        return self.all_gradient.new_tensor(local)

    def vector_all(self, local, previous):
        difference = local[..., :3] - previous[..., :3]
        return -((self.all_mass_dt[..., None] * difference).sum(1)
                 + (self.all_gradient * local[..., 3:4]).sum(1))

    @lru_cache(maxsize=40)
    def reference_current(self, index):
        return self.vector_all(self.reference_nodes(index), self.reference_nodes(index - 1))

    def predicted_current(self, prediction, previous):
        return self.vector_all(prediction[0, self.all_nodes].double(), previous[0, self.all_nodes].double())

    @lru_cache(maxsize=40)
    def reference_energy(self, index):
        vector = self.reference_current(index)[self.fit_mask] * self.edge_root_weight[:, None]
        energy = vector.square().mean()
        if not torch.isfinite(energy) or energy <= 0:
            raise ValueError(f"第 {index} 步的有限元界面电流参考能量无效")
        return energy

    def signed_vector_residual(self, index, prediction, previous):
        # 标量电势取当前帧；矢势误差取本窗口相邻两帧的差，保留滚动梯度。
        current_error = prediction[0, self.nodes].double() - self.reference_nodes(index)[self.fit_mask]
        previous_A_error = (previous[0, self.nodes, :3].double()
                            - self.reference_nodes(index-1)[self.fit_mask, :, :3])
        residual = torch.cat((current_error[..., :3] - previous_A_error, current_error[..., 3:4]), dim=-1)
        return self.vector(residual)

    def window_loss(self, index, prediction, previous):
        return self.signed_vector_residual(index, prediction, previous).square().mean() / self.reference_energy(index)

    def bind(self, index, previous):
        # 单步线性方程固定的是模型上一帧。标签电流始终由相邻的两帧真值构造。
        # 把两种上一帧的差移到右端，首步已实现的线性读出求解器即可原样复用。
        frame = copy(self)
        frame.index = index
        frame.active_frame = None
        frame.original_energy = self.reference_current(index)[self.fit_mask].square().mean()
        frame.energy = self.reference_energy(index)
        frame.target = self.reference_nodes(index)[self.fit_mask].clone()
        previous_label = self.reference_nodes(index - 1)[self.fit_mask]
        frame.target[..., :3] += previous[0, self.nodes, :3].double() - previous_label[..., :3]
        frame.activated_at = frame.refiner = frame.precision_origin = None
        frame.joint_optimizer = frame.joint_saved = frame.first_joint_pass = None
        frame.joint_last_change = 0.
        frame.data_focus_at = None
        frame.data_momentum_pending = False
        frame.data_trial_fraction = 1.
        frame.data_last_lr = 0.
        frame.data_backtracks = 0
        frame.data_last_realign = False
        frame.data_readout_updates = 0
        frame.last_data_readout_fraction = 0.
        frame.fixed_feature_data_floor = None
        frame.feature_mode = ""
        frame.feature_trial_fraction = 1.
        frame.feature_last_lr = 0.
        frame.feature_backtracks = 0
        frame.feature_steps = 0
        frame.feature_realign = True
        frame.head_previous_loss = None
        frame.expanded_basis = None
        frame.expanded_head_rank = 0
        frame.expanded_head_updates = 0
        frame.last_bias_recovery_at = -1
        frame.last_recurrent_recovery_at = -1
        frame.last_expanded_fraction = 0.
        frame.full_feature_data_floor = None
        frame.profiled_body_updates = 0
        frame.last_profiled_body_lr = 0.
        return frame



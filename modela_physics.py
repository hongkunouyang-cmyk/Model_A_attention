"""物理约束接口。实际方程可以通过 PhysicsRule 接入，网格或算子可保存在规则对象中。"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class StepContext:
    """当前物理步。previous 在本步的优化迭代中固定。节点轴必须对齐。"""

    index: int
    previous: Tensor           # [B, N, C]
    forcing: Tensor            # [B, N, F]
    embedding: Tensor          # [B, N, E]
    time: Tensor | None = None # [B]，可选
    dt: float | None = None
    previous_forcing: Tensor | None = None  # 可观测的上一步激励，仅用于网络输入


@dataclass(frozen=True)
class PhysicsResult:
    """loss 参与反传，可以是势能。metric 是非负标量，单独用于验收。"""

    loss: Tensor
    metric: Tensor
    components: dict[str, Tensor] | None = None
    boundary_loss: Tensor | None = None
    boundary_metric: Tensor | None = None

    @classmethod
    def from_residual(cls, residual: Tensor):
        """已组装的残差逐项平方再平均；多个方程的量纲由调用者先处理。"""
        if residual.numel() == 0:
            raise ValueError("物理残差为空")
        mse = residual.square().mean()
        return cls(loss=mse, metric=mse.detach().sqrt())


PhysicsRule = Callable[[Tensor, StepContext], PhysicsResult]


def demo_mean_balance(prediction: Tensor, step: StepContext) -> PhysicsResult:
    """合成标量例子：以常数 1 为检验函数，在等权节点上检验平均增量平衡。"""
    weak_residual = (prediction - step.previous - step.forcing).mean(dim=1)
    return PhysicsResult.from_residual(weak_residual)


def _sparse_tensor(matrix, dtype):
    matrix = matrix.tocoo()
    indices = np.vstack((matrix.row, matrix.col)).astype(np.int64, copy=False)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices), torch.as_tensor(matrix.data, dtype=dtype),
        matrix.shape, dtype=dtype, check_invariants=True,
    ).coalesce()


class _StaticAirElimination:
    """用原有限元空气块计算导体残差中的 Schur 补项。"""

    def __init__(self, air_stiffness, air_from_conductor, conductor_from_air):
        self.stiffness = air_stiffness.astype(np.float64, copy=False)
        self.air_from_conductor = air_from_conductor
        self.conductor_from_air = conductor_from_air

    @cached_property
    def factor(self):
        from scipy.sparse.linalg import splu

        diagonal = self.stiffness.diagonal()
        if not np.isfinite(diagonal).all() or (diagonal <= 0).any():
            raise ValueError("空气域自由磁矢位的刚度矩阵对角元无效")

        # 只在 LU 的稀疏模式中去掉装配舍入量，避免三分量之间的虚假填充。
        # 求解后用未修改的刚度矩阵检查残差，必要时迭代修正。
        factor_matrix = self.stiffness.copy()
        scale = np.sqrt(diagonal)
        threshold = 64 * np.finfo(factor_matrix.dtype).eps * scale
        threshold = np.repeat(threshold, np.diff(factor_matrix.indptr))
        threshold *= scale[factor_matrix.indices]
        factor_matrix.data[np.abs(factor_matrix.data) < threshold] = 0.
        del threshold
        factor_matrix.eliminate_zeros()
        return splu(factor_matrix.tocsc(), permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0., options={"SymmetricMode": True})

    def contribution(self, field, *, transpose=False):
        if transpose:
            matrix = self.stiffness.T
            to_air = self.conductor_from_air.T
            from_air = self.air_from_conductor.T
            trans = "T"
        else:
            matrix = self.stiffness
            to_air = self.air_from_conductor
            from_air = self.conductor_from_air
            trans = "N"
        rhs = to_air @ field
        solution = self.factor.solve(rhs, trans=trans)
        tolerance = 1e-10 * np.max(np.abs(rhs), axis=0)
        error = rhs - matrix @ solution
        if (np.max(np.abs(error), axis=0) > tolerance).any():
            solution += self.factor.solve(error, trans=trans)
            error = rhs - matrix @ solution
        if not np.isfinite(error).all() or (np.max(np.abs(error), axis=0) > tolerance).any():
            raise FloatingPointError("空气域磁矢位消元未达到原有限元方程的残差精度")
        return -(from_air @ solution)

    def cuda_response(self, device):
        """在 GPU 分块生成固定的 -K_ca K_aa^{-1} K_ac，随后只需矩阵乘法。"""
        from time import monotonic

        def csr(matrix):
            matrix = matrix.tocsr()
            matrix.sort_indices()
            return torch.sparse_csr_tensor(
                torch.as_tensor(matrix.indptr, device=device),
                torch.as_tensor(matrix.indices, device=device),
                torch.as_tensor(matrix.data, device=device, dtype=torch.float64),
                size=matrix.shape, device=device, check_invariants=True,
            )

        # SuperLU: Pr K_aa Pc = L U。让两侧的耦合矩阵使用同一排列。
        rows = np.argsort(self.factor.perm_r)
        cols = np.argsort(self.factor.perm_c)
        stiffness = csr(self.stiffness[rows][:, cols])
        to_air = csr(self.air_from_conductor[rows])
        from_air = csr(self.conductor_from_air[:, cols])
        lower, upper = csr(self.factor.L), csr(self.factor.U)
        del self.factor  # GPU 已持有两个三角因子，释放主存中的 SuperLU 分解。

        def solve(rhs):
            y = torch.triangular_solve(rhs, lower, upper=False, unitriangular=True).solution
            return torch.triangular_solve(y, upper, upper=True).solution

        width = to_air.size(1)
        response = torch.empty((from_air.size(0), width), device=device, dtype=torch.float64)
        block_size = 32
        print(f"Preparing static air operator on {device}: {tuple(response.shape)}", flush=True)
        last_report = monotonic()
        for start in range(0, width, block_size):
            stop = min(start + block_size, width)
            basis = response.new_zeros((width, stop - start))
            basis[start:stop].fill_diagonal_(1)
            rhs = torch.sparse.mm(to_air, basis)
            solution = solve(rhs)
            tolerance = 1e-10 * rhs.abs().amax(dim=0)
            error = rhs - torch.sparse.mm(stiffness, solution)
            if not (error.abs().amax(dim=0) <= tolerance).all():
                solution += solve(error)
                error = rhs - torch.sparse.mm(stiffness, solution)
                if not (error.abs().amax(dim=0) <= tolerance).all():
                    raise FloatingPointError("GPU 空气域消元未达到原有限元方程的残差精度")
            response[:, start:stop] = -torch.sparse.mm(from_air, solution)
            if monotonic() - last_report >= 15 or stop == width:
                print(f"Static air operator: {stop}/{width} columns", flush=True)
                last_report = monotonic()
        return response

    def load_cuda_response(self, device, cache_dir):
        if cache_dir is None:
            return self.cuda_response(device)

        from hashlib import sha256
        from tempfile import NamedTemporaryFile

        # 每一行、列的顺序和所有系数均纳入缓存键，与时步、标签和模型权重无关。
        signature = sha256(b"modela-static-air-fp64-v1")
        for matrix in (self.stiffness, self.air_from_conductor, self.conductor_from_air):
            signature.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
            for array in (matrix.indptr, matrix.indices, matrix.data):
                signature.update(array.dtype.str.encode())
                signature.update(memoryview(np.ascontiguousarray(array)).cast("B"))
        cache_dir = Path(cache_dir)
        path = cache_dir / f"air_{signature.hexdigest()}.npy"
        shape = (self.conductor_from_air.shape[0], self.air_from_conductor.shape[1])
        if path.is_file():
            try:
                stored = np.load(path, mmap_mode="c", allow_pickle=False)
                if stored.shape == shape and stored.dtype == np.float64 and np.isfinite(stored).all():
                    print(f"Loaded static air operator from cache on {device}: {shape}", flush=True)
                    return torch.as_tensor(stored, device=device)
                del stored
            except (ValueError, EOFError, OSError):
                pass
            print(f"Rebuilding unreadable static air cache: {path}", flush=True)

        response = self.cuda_response(device)
        temporary = None
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=cache_dir, prefix=".air_", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                np.save(handle, response.cpu().numpy(), allow_pickle=False)
            temporary.replace(path)
            print(f"Saved static air operator to {path}", flush=True)
        except OSError as exc:
            print(f"Static air operator is resident on {device}; could not save cache: {exc}", flush=True)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return response


class _AirContribution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, field, elimination):
        ctx.elimination = elimination
        values = field.detach().to(device="cpu", dtype=torch.float64).numpy()
        return field.new_tensor(elimination.contribution(values))

    @staticmethod
    def backward(ctx, gradient):
        values = gradient.detach().to(device="cpu", dtype=torch.float64).numpy()
        return gradient.new_tensor(ctx.elimination.contribution(values, transpose=True)), None


class ConductorPointConstraints(nn.Module):
    """导体弱式方程、固定值和接触连续性。输入为按 global_ids 排列的物理量 [B,N,4]。

    两个控制方程组装到各自的自由度。接触两侧共用一条平衡行。
    磁矢位所需的空气场由原有限元方程消元，训练仍使用导体节点的预测。
    """

    channels = ("Ax", "Ay", "Az", "phi")
    charge_group_names = ("charge_interior", "insulation_weak", "input_flux_weak", "contact_flux_weak")

    def __init__(self, folder, field_scale, *, dtype=torch.float32, fem_folder=None,
                 dt=1e-5, forcing_scale=2e9):
        super().__init__()
        from scipy.io import loadmat

        self.folder = Path(folder)
        self.fem_folder = Path(fem_folder) if fem_folder else self.folder.parent.parent / "理想接触平面"
        if not np.isfinite([dt, forcing_scale]).all() or min(dt, forcing_scale) <= 0:
            raise ValueError("时间步长和激励参考量须为正数")
        self.dt = float(dt)
        self.forcing_scale = float(forcing_scale)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("dtype 应为浮点类型")
        scale = torch.as_tensor(field_scale, dtype=dtype).detach().clone()
        if scale.shape != (4,) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("field_scale 需为四个有限正数，顺序为 Ax、Ay、Az、phi")
        self.register_buffer("field_scale", scale)

        def read(filename, *keys):
            return loadmat(self.folder / filename, variable_names=list(keys))

        xyz = read("X_node_xyz.mat", "node_xyz")["node_xyz"]
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError("node_xyz 应为有限的 [全局节点数,3] 坐标")
        n = len(xyz)
        phi = read("1dt.mat", "phi_valid")["phi_valid"]
        if phi.shape != (n, 1) or not np.isin(phi, (0, 1)).all():
            raise ValueError("phi_valid 尺寸或取值与坐标表不一致")
        self._valid = phi[:, 0].astype(bool)
        self._rows = np.flatnonzero(self._valid)
        if not self._rows.size:
            raise ValueError("没有有效导体节点")
        global_ids = self._rows + 1
        self.register_buffer("global_ids", torch.from_numpy(global_ids))
        self.register_buffer("coordinates", torch.as_tensor(xyz[self._rows], dtype=dtype).unsqueeze(0))
        # 下标为 MATLAB 全局号，值为 Python 导体局部行，空气为 -1。
        local = np.full(n + 1, -1, dtype=np.int64)
        local[global_ids] = np.arange(len(global_ids))

        def integer_ids(values, name):
            values = np.asarray(values)
            if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
                raise ValueError(f"{name} 含非整数编号")
            if ((values < 1) | (values > n)).any():
                raise ValueError(f"{name} 含越界的全局编号")
            return values.astype(np.int64)

        def member_rows(values, name, *, intersect=False):
            ids = integer_ids(values, name).ravel()
            if np.unique(ids).size != ids.size:
                raise ValueError(f"{name} 含重复编号")
            found = local[ids]
            if not intersect and (found < 0).any():
                raise ValueError(f"{name} 含非导体节点")
            return found[found >= 0]

        def node_table(filename, key, *, intersect=False):
            table = read(filename, key)[key]
            if table.ndim != 2 or table.shape[1] != 4:
                raise ValueError(f"{key} 必须有四列 [全局号,x,y,z]")
            ids = integer_ids(table[:, 0], key)
            if not np.array_equal(xyz[ids-1], table[:, 1:]):
                raise ValueError(f"{key} 的编号与坐标不匹配")
            return torch.from_numpy(member_rows(ids, key, intersect=intersect))

        materials = read("material_global_node_ids.mat", "copper_global_ids", "aluminum_global_ids")
        cu = member_rows(materials["copper_global_ids"], "copper_global_ids")
        al = member_rows(materials["aluminum_global_ids"], "aluminum_global_ids")
        if not np.array_equal(np.sort(np.r_[cu, al]), np.arange(len(global_ids))):
            raise ValueError("铜铝节点清单须互斥且覆盖全部有效导体节点")
        tag = np.empty(len(global_ids), dtype=np.int64)
        tag[cu], tag[al] = 2, 3
        self.register_buffer("material_tag", torch.from_numpy(tag))
        # sigma.m 给出的材料属性；点值条件独立于电导率。单元积分按单元材料标签取值。
        self.register_buffer("sigma_by_node", torch.as_tensor(np.where(tag == 2, 5e7, 3e7), dtype=dtype))


        for component in self.channels[:3]:
            key = component + "_zero_nodes"
            rows = node_table("outer_magnetic_vector_potential_nodes.mat", key, intersect=True)
            self.register_buffer(component + "_rows", rows)
        self.register_buffer("phi_rows", node_table("ground_nodes.mat", "ground_nodes"))
        projection = torch.ones((1, len(global_ids), 4), dtype=torch.bool)
        for col, name in enumerate(self.channels):
            projection[:, getattr(self, name + "_rows"), col] = False
        self.register_buffer("projection", projection, persistent=False)
        # 这两个集合是位置索引，未将自然边界条件替换成逐点零场值条件。
        self.register_buffer("insulation_rows", node_table("electrical_insulation_nodes.mat", "electrical_insulation_nodes"))
        self.register_buffer("input_rows", node_table("J_input_face_nodes.mat", "J_input_face_nodes"))
        pairs = read("ideal_contact_node_pairs.mat", "ideal_contact_node_pairs")["ideal_contact_node_pairs"]
        if pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs):
            raise ValueError("接触配对须为非空 [P,2] 全局编号")
        ids = integer_ids(pairs, "接触配对")
        indices = member_rows(ids.ravel(), "接触配对").reshape(-1, 2)
        left, right = indices.T
        if (tag[left] == tag[right]).any() or not np.array_equal(xyz[ids[:,0]-1], xyz[ids[:,1]-1]):
            raise ValueError("接触两端须属于不同材料并且坐标相同")
        self.register_buffer("pairs", torch.from_numpy(indices))
        self._prepare_control_equations(xyz, tag, dtype)

    def _prepare_control_equations(self, xyz, material_tag, dtype):
        """组装磁场和电荷守恒的全部独立导体弱式行。"""
        from scipy.io import loadmat

        fem_folder = self.fem_folder
        initial_path = fem_folder / "info_initial.mat"
        matrix_path = fem_folder / "info_A_M_volumn.mat"
        if not initial_path.is_file() or not matrix_path.is_file():
            raise FileNotFoundError("缺少理想接触平面的 info_initial.mat 或 info_A_M_volumn.mat")

        initial = loadmat(initial_path, variable_names=["n_con", "MM_con", "index_A", "index_fy"])
        conductor_ids = initial["n_con"].ravel().astype(np.int64)
        if not np.array_equal(conductor_ids, self.global_ids.cpu().numpy()):
            raise ValueError("有限元弱式矩阵的导体节点顺序与训练数据不一致")
        if not np.array_equal(initial["MM_con"].T, xyz[conductor_ids - 1]):
            raise ValueError("有限元网格坐标与网络导体坐标不一致")

        matrices = loadmat(matrix_path, variable_names=[
            "A", "M", "boundary_nodes", "boundary_nodes_con", "boundary_edges_con",
        ])
        stiffness = matrices["A"].tocsr()
        transient = matrices["M"].tocsr()
        stiffness.eliminate_zeros()
        transient.eliminate_zeros()
        node_count = len(xyz)
        conductor_count = len(conductor_ids)
        system_size = 3 * node_count + conductor_count
        if stiffness.shape != (system_size, system_size) or transient.shape != stiffness.shape:
            raise ValueError("有限元 A、M 的尺寸与当前全局节点、导体节点数量不一致")

        # 有限元编号与网络列顺序一一对应。每一分量分别判定定值自由度。
        dofs = np.stack((
            conductor_ids - 1,
            node_count + conductor_ids - 1,
            2 * node_count + conductor_ids - 1,
            3 * node_count + np.arange(conductor_count),
        ))
        columns = dofs.ravel()
        fixed = np.zeros_like(dofs, dtype=bool)
        for component, name in enumerate(self.channels):
            fixed[component, getattr(self, name + "_rows").numpy()] = True
        boundary = matrices["boundary_nodes"]
        fixed_magnetic = []
        for component in range(3):
            fixed_ids = boundary[3, boundary[component] == -1].astype(np.int64) - 1
            if not np.array_equal(np.intersect1d(fixed_ids, self._rows), self._rows[fixed[component]]):
                raise ValueError(f"{self.channels[component]} 的定值节点与原有限元不一致")
            fixed_magnetic.append(fixed_ids + component * node_count)
        ground = matrices["boundary_nodes_con"]
        ground_rows = ground[1, ground[0] == -10].astype(np.int64) - 1
        if not np.array_equal(np.sort(ground_rows), np.flatnonzero(fixed[3])):
            raise ValueError("接地节点与原有限元不一致")

        # 使用原矩阵合并时的主从方向，接触点的独立检验函数支撑在两侧单元。
        pairs = initial["index_fy"].T.astype(np.int64) - 1
        if (pairs.shape != self.pairs.shape or ((pairs < 0) | (pairs >= conductor_count)).any()
                or not np.array_equal(conductor_ids[pairs], initial["index_A"].T)
                or set(map(tuple, np.sort(pairs, axis=1))) !=
                   set(map(tuple, np.sort(self.pairs.numpy(), axis=1)))):
            raise ValueError("有限元接触配对与导体节点表不一致")
        first, second = pairs.T
        stiffness, transient = self._merge_contact_rows(stiffness, transient, dofs[:, first], dofs[:, second])
        balance = ~fixed
        balance[:, first] &= ~fixed[:, second]
        balance[:, second] = False
        air = np.setdiff1d(np.arange(3 * node_count), np.r_[dofs[:3].ravel(), *fixed_magnetic])

        air_row_counts = self._prepare_magnetic_equations(
            stiffness, transient, dofs, balance[:3], air, material_tag, node_count, dtype,
        )
        self._prepare_charge_equations(
            stiffness, transient, columns, balance[3], pairs, initial["MM_con"].T,
            matrices["boundary_edges_con"], dtype,
        )
        magnetic_names = self.channels[:3]
        self.coverage = {
            "conductor_nodes": conductor_count,
            "magnetic_balance_rows": dict(zip(magnetic_names, balance[:3].sum(axis=1).tolist())),
            "magnetic_dirichlet_dofs": dict(zip(magnetic_names, fixed[:3].sum(axis=1).tolist())),
            "magnetic_contact_balance_rows": dict(zip(magnetic_names, balance[:3, first].sum(axis=1).tolist())),
            "magnetic_rows_using_air": dict(zip(magnetic_names, air_row_counts)),
            "air_free_dofs": int(air.size),
            "air_field_equations": "eliminated using the original static air stiffness",
            "charge_equations": int(self.charge_stiffness.shape[0]),
            "charge_dirichlet_dofs": int(fixed[3].sum()),
            "charge_balance_rows": dict(zip(self.charge_group_names, torch.bincount(
                self.charge_group, minlength=len(self.charge_group_names),
            ).tolist())),
            "natural_boundary_method": "assembled weak charge balance",
        }

    @staticmethod
    def _merge_contact_rows(stiffness, transient, master, partner):
        from scipy import sparse

        # 原程序以 ±(从侧 - 主侧) 替换从侧行。同一行已合并时直接取主侧。
        count = master.size
        rows = np.arange(count)
        sign = np.repeat([1., 1., 1., -1.], master.shape[1])
        equality = sparse.csr_matrix(
            (np.r_[-sign, sign], (np.tile(rows, 2), np.r_[master.ravel(), partner.ravel()])),
            shape=(count, stiffness.shape[1]),
        )
        original = (stiffness[partner.ravel()] - equality).getnnz(axis=1) != 0
        if not original.any():
            return stiffness, transient
        # 也支持保存于接触预处理之前的体积分矩阵。
        merge = sparse.eye(stiffness.shape[0], format="csr") + sparse.csr_matrix(
            (np.ones(original.sum()), (master.ravel()[original], partner.ravel()[original])),
            shape=stiffness.shape,
        )
        return merge @ stiffness, merge @ transient

    def _prepare_magnetic_equations(self, stiffness, transient, dofs, balance, air, material_tag,
                                    node_count, dtype):
        columns = dofs.ravel()
        rows = dofs[:3][balance]
        k = stiffness[rows][:, columns]
        m = transient[rows][:, columns]
        k_air = stiffness[rows][:, air]
        if transient[air].nnz or transient[:, air].nnz:
            raise ValueError("当前消元要求空气域自由磁矢位方程没有时间项")

        scale = self.field_scale.numpy()
        column_scale = np.repeat(scale, dofs.shape[1])
        norm = (
            np.asarray(abs(k) @ column_scale).ravel()
            + np.asarray(abs(m) @ column_scale).ravel() / self.dt
            + np.asarray(abs(k_air) @ scale[air // node_count]).ravel()
        )
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("磁矢位弱式行的归一化尺度无效")
        self.register_buffer("control_stiffness", _sparse_tensor(k, dtype), persistent=False)
        self.register_buffer("control_transient", _sparse_tensor(m, dtype), persistent=False)
        self.register_buffer("control_row_scale", torch.as_tensor(norm, dtype=dtype), persistent=False)

        uses_air = k_air.getnnz(axis=1) != 0
        self._air_elimination = None
        self.register_buffer("air_response", None, persistent=False)
        if uses_air.any():
            air_from_conductor = stiffness[air][:, columns]
            coupled_columns = np.unique(air_from_conductor.indices)
            self._air_elimination = _StaticAirElimination(
                stiffness[air][:, air], air_from_conductor[:, coupled_columns], k_air[uses_air],
            )
            self.register_buffer("air_input_columns", torch.from_numpy(coupled_columns), persistent=False)
            self.register_buffer("air_balance_rows", torch.from_numpy(np.flatnonzero(uses_air)), persistent=False)

        group = np.concatenate([
            (material_tag[mask] - 2) * 3 + component for component, mask in enumerate(balance)
        ])
        self.register_buffer("control_group", torch.from_numpy(group), persistent=False)
        self.control_group_names = tuple(
            f"{material}_{component}_weak"
            for material in ("copper", "aluminum")
            for component in self.channels[:3]
        )
        for i, name in enumerate(self.control_group_names):
            self.register_buffer(name + "_rows", torch.from_numpy(np.flatnonzero(group == i)), persistent=False)
        return np.bincount(rows[uses_air] // node_count, minlength=3).tolist()

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare_device(self, cache_dir=None):
        if self.field_scale.is_cuda and self._air_elimination is not None and self.air_response is None:
            self.air_response = self._air_elimination.load_cuda_response(self.field_scale.device, cache_dir)

    def _prepare_charge_equations(self, stiffness, transient, columns, balance, pairs, xyz, faces, dtype):
        """电荷守恒弱式，右端为面通量积分；仅使用几何、矩阵和已知激励。"""
        from scipy import sparse

        count = len(xyz)
        phi_rows = np.arange(stiffness.shape[0] - count, stiffness.shape[0])
        outside = np.ones(stiffness.shape[1], dtype=bool)
        outside[columns] = False
        if stiffness[phi_rows][:, outside].nnz or transient[phi_rows][:, outside].nnz:
            raise ValueError("电势弱式引用了未预测的自由度")

        # 给定面使用轴对齐四边形的一致面质量矩阵，支持节点激励的双线性插值。
        rr, cc, vv = [], [], []
        for face in faces.T:
            if face[0] != -21:
                continue
            nodes = face[2:6].astype(np.int64) - 1
            vertices = xyz[nodes]
            span = np.ptp(vertices, axis=0)
            axes = np.flatnonzero(span > 1e-12)
            if len(axes) != 2 or np.unique(nodes).size != 4:
                raise ValueError("激励面需要四个不同节点的平面矩形")
            lower = vertices.min(axis=0)[axes]
            uv = (vertices[:, axes] - lower) / span[axes]
            if not np.allclose(uv, np.round(uv), atol=1e-9):
                raise ValueError("激励面非轴对齐矩形，需要与原网格一致的面求积")
            if len(np.unique(np.round(uv), axis=0)) != 4:
                raise ValueError("激励面四个角点不完整")
            area = np.prod(span[axes])
            for i, row in enumerate(nodes):
                for j, col in enumerate(nodes):
                    value = area * np.prod(np.where(np.isclose(uv[i], uv[j]), 1 / 3, 1 / 6))
                    rr.append(row)
                    cc.append(col)
                    vv.append(value)
        forcing = sparse.csr_matrix((vv, (rr, cc)), shape=(count, count))
        if not np.array_equal(np.flatnonzero(forcing.getnnz(axis=1)),
                              np.sort(self.input_rows.numpy())):
            raise ValueError("激励积分面与输入面节点表不一致")

        # 平衡行已在刚度和时间矩阵中合并。外部通量仍要按同一检验函数组装。
        first, second = pairs.T
        add_partner = sparse.csr_matrix((np.ones(len(pairs)), (first, second)), shape=forcing.shape)
        k = stiffness[phi_rows[balance]][:, columns]
        m = transient[phi_rows[balance]][:, columns]
        f = (forcing + add_partner @ forcing)[balance]
        scales = np.repeat(self.field_scale.numpy(), count)
        norm = np.asarray(abs(k) @ scales + abs(m) @ scales / self.dt
                          + abs(f) @ np.full(count, self.forcing_scale)).ravel()
        if not np.isfinite(norm).all() or (norm <= 0).any():
            raise ValueError("电荷守恒弱式参考尺度无效")
        for name, matrix in (("stiffness", k), ("transient", m), ("forcing", f)):
            self.register_buffer("charge_" + name, _sparse_tensor(matrix, dtype), persistent=False)
        self.register_buffer("charge_scale", torch.as_tensor(norm, dtype=dtype), persistent=False)
        groups = np.zeros(count, dtype=np.int64)
        groups[self.insulation_rows.numpy()] = 1
        groups[self.input_rows.numpy()] = 2
        groups[first] = 3
        self.register_buffer("charge_group", torch.from_numpy(groups[balance]), persistent=False)
        for i, name in enumerate(self.charge_group_names):
            self.register_buffer(name + "_rows", torch.from_numpy(np.flatnonzero(groups[balance] == i)),
                                 persistent=False)

    def project(self, prediction: Tensor) -> Tensor:
        """零 Dirichlet 条件用掩码精确施加，保持其余分量可微。"""
        if getattr(self, "boundary_mode", "hard") == "soft":
            return prediction
        return prediction * self.projection

    def charge_equation_mse(self, prediction: Tensor, step: StepContext, *, per_sample=False) -> dict[str, Tensor]:
        dt = self.dt if step.dt is None else step.dt
        if not np.isclose(dt, self.dt, rtol=1e-8, atol=0):
            raise ValueError("本算子按固定时间步构建，输入时间步不一致")
        current = prediction.permute(2, 1, 0).reshape(-1, prediction.shape[0])
        previous = step.previous.permute(2, 1, 0).reshape_as(current)
        forcing = step.forcing[..., 0].T
        residual = (torch.sparse.mm(self.charge_stiffness, current)
                    + torch.sparse.mm(self.charge_transient, (current - previous) / dt)
                    - torch.sparse.mm(self.charge_forcing, forcing)).T / self.charge_scale
        return self._group_losses(residual,self.charge_group_names,per_sample=per_sample)

    def read_frame(self, index: int):
        """返回本步绝对场、外部激励、时间，三者与 coordinates 共用导体节点顺序。"""
        from scipy.io import loadmat

        path = self.folder / f"{index}dt.mat"
        mat = loadmat(path, variable_names=["data", "phi_valid", "step_index", "time_s"])
        data = mat["data"]
        if data.shape != (len(self._valid), 5) or mat["step_index"].item() != index:
            raise ValueError(f"{path.name} 的步号或尺寸错误")
        if not np.array_equal(mat["phi_valid"], self._valid[:, None]):
            raise ValueError(f"{path.name} 的导体掩码发生变化")
        selected = data[self._rows]
        time_s = mat["time_s"].item()
        if not np.isfinite(selected).all() or not np.isfinite(time_s):
            raise ValueError(f"{path.name} 的导体数据或时间含非有限值")
        frame = self.coordinates.new_tensor(selected).unsqueeze(0)
        return frame[..., :4], frame[..., 4:5], self.coordinates.new_tensor([time_s])

    def group_mse(self, prediction: Tensor, *, per_sample=False) -> dict[str, Tensor]:
        """各组归一化 MSE，可用于定位最差边界或分量。"""
        if prediction.ndim != 3 or prediction.shape[1:] != (self.global_ids.numel(), 4):
            raise ValueError("预测应为 [B,导体节点数,4]，节点按 global_ids 排列")
        scaled = prediction / self.field_scale
        groups = {}
        for col, component in enumerate(self.channels):
            rows = getattr(self, component + "_rows")
            if rows.numel():
                groups[component + "_zero"] = scaled[:,rows,col].square().mean(dim=1 if per_sample else None)
        left, right = self.pairs.unbind(1)
        jump = scaled.index_select(1, left) - scaled.index_select(1, right)
        for col, component in enumerate(self.channels):
            groups[component + "_contact"] = jump[...,col].square().mean(dim=1 if per_sample else None)
        return groups

    def control_equation_mse(self, prediction: Tensor, step: StepContext, *, per_sample=False) -> dict[str, Tensor]:
        """式 (4x)、(4y)、(4z) 在铜、铝自由度上的无量纲弱式 MSE。"""
        if step.previous.shape != prediction.shape:
            raise ValueError("控制方程需要与当前预测同形状的上一时步场")
        batch_size = prediction.size(0)
        current = prediction.permute(2, 1, 0).reshape(-1, batch_size)
        previous = step.previous.permute(2, 1, 0).reshape_as(current)
        residual = (
            torch.sparse.mm(self.control_stiffness, current)
            + torch.sparse.mm(self.control_transient, (current - previous) / self.dt)
        )
        if self._air_elimination is not None:
            coupled_field = current.index_select(0, self.air_input_columns)
            if current.is_cuda:
                if self.air_response is None:
                    self.prepare_device()
                air_term = (self.air_response @ coupled_field.to(self.air_response.dtype)).to(current.dtype)
            else:
                air_term = _AirContribution.apply(coupled_field, self._air_elimination)
            residual = residual.index_add(0, self.air_balance_rows, air_term)
        residual = residual.T / self.control_row_scale

        return self._group_losses(residual,self.control_group_names,per_sample=per_sample)

    def _group_losses(self,residual,names,*,per_sample=False):
        groups = {}
        for name in names:
            rows = getattr(self, name + "_rows")
            if rows.numel():
                groups[name] = residual.index_select(1,rows).square().mean(dim=1 if per_sample else None)
        return groups

    def forward(self, prediction: Tensor, step: StepContext) -> PhysicsResult:
        boundary = self.group_mse(prediction)
        equations = self.charge_equation_mse(prediction, step)
        equations.update(self.control_equation_mse(prediction, step))
        pde = torch.stack(tuple(equations.values()))
        bc = torch.stack(tuple(boundary.values()))
        return PhysicsResult(loss=pde.mean(), metric=pde.detach().amax().sqrt(),
                             components={**equations, **boundary},
                             boundary_loss=bc.mean(), boundary_metric=bc.detach().amax().sqrt())

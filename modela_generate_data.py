"""生成导体时步数据，供 Transolver 和逐时步训练使用。

运行本文件后，modela_split_data/coordinates.mat 存 [x,y,z]，
inputs/kdt.mat 存本步 I，targets/kdt.mat 存本步 [Ax,Ay,Az,phi]。
矩阵均按同一份升序 MATLAB 全局节点号排列，保持原始单位与精度。
SplitData.model_inputs(k, previous) 只读输入，返回归一化的 fx、embedding。
previous 使用原始物理单位；原生网络的输出用 SplitData.decode_prediction 还原。
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


DEFAULT_FOLDER = "modela_split_data"


@lru_cache(maxsize=64)
def _reference(values: tuple, device, dtype):
    """每组固定尺度只向相同设备和精度传输一次。"""
    import torch
    with torch.inference_mode(False):
        return torch.tensor(values, device=device, dtype=dtype)


@dataclass(frozen=True)
class ConductorNormalization:
    """网络的固定参考量。坐标范围来自已知网格，激励和场的参考量可显式指定。"""

    xyz_center: tuple[float, ...]
    xyz_radius: tuple[float, ...]
    forcing_scale: float = 2e9  # 这组已知外加波形的峰值，A/m²
    field_scale: tuple[float, ...] = (0.01, 0.01, 0.01, 1.0)
    time_scale: float = 1e-6  # 仅在显式启用网络时间输入时使用，秒

    def __post_init__(self):
        if (len(self.xyz_center) != 3 or len(self.xyz_radius) != 3 or len(self.field_scale) != 4
                or not np.isfinite(self.xyz_center).all()):
            raise ValueError("归一化需提供三个坐标中心、三个半跨度和四个场参考量")
        scales = np.asarray((*self.xyz_radius, self.forcing_scale, *self.field_scale, self.time_scale))
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("归一化参考量应为有限正数")

    @classmethod
    def from_coordinates(cls, coordinates: Tensor, **references):
        """假设一个固定网格；退化坐标轴变换为零。全程只使用已知几何。"""
        if coordinates.ndim != 3 or coordinates.shape[0] != 1 or coordinates.shape[-1] != 3:
            raise ValueError("构建导体归一化需要 [1,N,3] 的网格坐标")
        xyz = coordinates.detach()[0].double()
        low, high = xyz.amin(dim=0), xyz.amax(dim=0)
        radius = (high - low) / 2
        return cls(tuple(((high + low) / 2).tolist()),
                   tuple(radius.masked_fill(radius == 0, 1).tolist()), **references)

    def model_inputs(self, previous: Tensor, forcing: Tensor, coordinates: Tensor,
                     time: Tensor | None = None, *, previous_scaled: Tensor | None = None) -> dict:
        if previous.shape[-1] != 4 or forcing.shape[-1] != 1 or coordinates.shape[-1] != 3:
            raise ValueError("导体网络需要四个历史场分量、一个激励通道和三个坐标分量")
        if previous_scaled is not None and previous_scaled.shape != previous.shape:
            raise ValueError("归一化历史状态须与物理历史状态形状相同")
        history = previous / self.field_reference(previous) if previous_scaled is None else previous_scaled
        center = _reference(tuple(self.xyz_center), coordinates.device, coordinates.dtype)
        radius = _reference(tuple(self.xyz_radius), coordinates.device, coordinates.dtype)
        xyz = (coordinates - center) / radius
        inputs = {"fx": assemble_fx(history, forcing / self.forcing_scale), "embedding": xyz}
        if time is not None:
            inputs["time"] = time / self.time_scale
        return inputs

    def decode_prediction(self, output: Tensor) -> Tensor:
        """将网络输出按 [Ax,Ay,Az,phi] 还原为物理量，保留反传所需的计算图。"""
        return output * self.field_reference(output)

    def field_reference(self, field: Tensor) -> Tensor:
        return _reference(tuple(self.field_scale), field.device, field.dtype)

@dataclass(frozen=True)
class TrainingStep:
    forcing: Tensor                # [B,N,F]，可观测的激励
    target: Tensor                 # [B,N,C]，仅供外部监督
    time: Tensor | None = None
    normalization: ConductorNormalization | None = None
    index: int | None = None
    dt: float | None = None


def assemble_fx(previous: Tensor, forcing: Tensor) -> Tensor:
    """只接纳历史状态和当前激励。时间循环负责提供已验收的 previous。"""
    import torch
    return torch.cat((previous, forcing), dim=-1)


def _read(path: Path, keys=None) -> dict:
    from scipy.io import loadmat
    return {k: v for k, v in loadmat(path, variable_names=keys).items() if not k.startswith("__")}


def _compare_file(path: Path, expected: dict, *, write: bool) -> None:
    from scipy.io import savemat
    if write:
        savemat(path, expected, do_compression=True)
    actual = _read(path)
    if actual.keys() != expected.keys():
        raise ValueError(f"{path} 的变量清单不符合输入/标签分离格式")
    for key, value in expected.items():
        if actual[key].dtype != value.dtype or not np.array_equal(actual[key], value):
            raise ValueError(f"{path}: {key} 与源数据不一致")


def _materialize(source: Path, output: Path, count: int, *, write: bool) -> None:
    xyz = _read(source / "X_node_xyz.mat", ["node_xyz"])["node_xyz"]
    valid = _read(source / "1dt.mat", ["phi_valid"])["phi_valid"]
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or valid.shape != (len(xyz), 1)
            or not np.isin(valid, (0, 1)).all() or not valid.any()):
        raise ValueError("坐标与 phi_valid 的行数、形状或标记不正确")
    rows = np.flatnonzero(valid[:, 0])
    ids = (rows + 1).astype(np.int64).reshape(-1, 1)
    coords = xyz[rows]
    if not np.isfinite(coords).all():
        raise ValueError("导体坐标含非有限数")
    for sub in ("inputs", "targets"):
        folder = output / sub
        if write:
            folder.mkdir()
        elif {p.name for p in folder.glob("*dt.mat")} != {f"{k}dt.mat" for k in range(1, count + 1)}:
            raise ValueError(f"{folder} 的已有时步集合与本次要求不符")
    _compare_file(output / "coordinates.mat", {"xyz": coords, "global_node_ids": ids}, write=write)
    last_time = -np.inf
    for k in range(1, count + 1):
        name = f"{k}dt.mat"
        mat = _read(source / name, ["data", "phi_valid", "columns", "time_s", "step_index"])
        data = mat["data"]
        order = [cell.item() for cell in mat["columns"].ravel()]
        if order != ["Ax", "Ay", "Az", "phi", "I"] or data.shape != (len(xyz), 5):
            raise ValueError(f"{name} 的列定义或矩阵形状不正确")
        if mat["step_index"].item() != k or not np.array_equal(mat["phi_valid"], valid):
            raise ValueError(f"{name} 的步号或导体编号与基准不符")
        t = mat["time_s"].item()
        if not np.isfinite(t) or t <= last_time:
            raise ValueError(f"{name} 时间未严格递增")
        last_time = t
        drive = data[rows, 4:5]
        target = data[rows, :4]
        if not np.isfinite(drive).all() or not np.isfinite(target).all():
            raise ValueError(f"{name} 含无效的导体激励或标签")
        meta = dict(global_node_ids=ids, step_index=mat["step_index"], time_s=mat["time_s"])
        _compare_file(output / "inputs" / name, {"I": drive, **meta}, write=write)
        _compare_file(output / "targets" / name, {"target": target, **meta}, write=write)


def generate(source: Path, output: Path, count: int = 200) -> None:
    """逐文件回读核对后发布。重复运行时校验已有输出，避免覆盖不同内容。"""
    source, output = Path(source).resolve(), Path(output).resolve()
    if count < 1 or source == output:
        raise ValueError("需要正数个时步和独立的输出目录")
    if output.exists():
        _materialize(source, output, count, write=False)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".modela_generate_", dir=output.parent) as scratch:
        pending = Path(scratch) / "export"
        pending.mkdir()
        _materialize(source, pending, count, write=True)
        try:
            pending.rename(output)
        except FileExistsError:
            _materialize(source, output, count, write=False)


class SplitData:
    """只读输入与监督数据的两个入口。创建对象、推理和构造零初态均不读取标签。"""

    def __init__(self, folder: Path, *, dtype=None, device=None, normalization: ConductorNormalization | None = None):
        import torch
        self.folder = Path(folder)
        mat = _read(self.folder / "coordinates.mat", ["xyz", "global_node_ids"])
        self.global_ids = mat["global_node_ids"].ravel()
        xyz = mat["xyz"]
        if (xyz.shape != (len(self.global_ids), 3) or not len(xyz) or not np.isfinite(xyz).all()
                or not np.issubdtype(self.global_ids.dtype, np.integer)
                or self.global_ids[0] < 1 or (np.diff(self.global_ids) <= 0).any()):
            raise ValueError("coordinates.mat 中坐标或全局行号无效")
        self.coordinates = torch.as_tensor(xyz, dtype=dtype or torch.float32, device=device).unsqueeze(0)
        self.normalization = normalization or ConductorNormalization.from_coordinates(self.coordinates)
        self._inputs = {}
        self._targets = {}
        self._times = {0: 0.0}
        self.prediction_cache = {}

    def preload(self, indices: Iterable[int], *, first_target: int = 1) -> int:
        """一次读取并校验各步，激励和标签分开驻留在坐标所在设备。返回缓存的字节数。"""
        inputs, targets = self._read_frames(indices, first_target=first_target)
        self._cache_frames(inputs, targets)
        return sum(t.numel() * t.element_size() for frames in (self._inputs, self._targets) for t, _ in frames.values())

    def _cache_frames(self, inputs, targets):
        import torch
        if self.coordinates.is_cuda:
            consumer = torch.cuda.current_stream(self.coordinates.device)
            for frames in (inputs, targets):
                for tensor, _ in frames.values():
                    tensor.record_stream(consumer)
        self._inputs.update(inputs)
        self._targets.update(targets)
        self._times.update((i, time) for i, (_, time) in inputs.items())

    def _read_frames(self, indices, *, first_target=1, async_copy=False):
        inputs, targets = {}, {}
        for index in indices:
            forcing, time = (self._inputs[index] if index in self._inputs else
                             self._frame(index, labels=False, async_copy=async_copy))
            inputs[index] = forcing, time
            if index >= first_target:
                target, label_time = (self._targets[index] if index in self._targets else
                                      self._frame(index, labels=True, async_copy=async_copy))
                if time != label_time:
                    raise ValueError(f"时步 {index} 的输入与监督时间不一致")
                targets[index] = target, time
        return inputs, targets

    def input_time(self, index: int) -> float:
        if index in self._inputs:
            return self._inputs[index][1]
        if index not in self._times:
            path = self.folder / "inputs" / f"{index}dt.mat"
            meta = _read(path, ["step_index", "time_s"])
            time = meta["time_s"].item()
            if meta["step_index"].item() != index or not np.isfinite(time):
                raise ValueError(f"{path} 的步号或时刻无效")
            self._times[index] = time
        return self._times[index]

    def prefetch_pairs(self, first: int, last: int, *, dt: float, include_targets: bool = True) -> Iterator[int]:
        """先备齐两步，第二步时预取下一组；已读时步持续保留在设备上。"""
        import torch
        device = self.coordinates.device
        stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None

        def load_pair(start, previous_time):
            indices = range(start, min(start + 1, last) + 1)
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                inputs, targets = self._read_frames(indices, first_target=first if include_targets else last + 1,
                                                     async_copy=stream is not None)
                for index in indices:
                    time = inputs[index][1]
                    if not np.isclose(time - previous_time, dt, rtol=1e-8, atol=0):
                        raise ValueError(f"时步 {index} 的时间增量与固定步长 {dt} 不一致")
                    previous_time = time
                if stream is not None:
                    stream.synchronize()  # 仅后台线程等本组传输完成
            return inputs, targets

        if not 1 <= first <= last or not np.isfinite(dt) or dt <= 0:
            raise ValueError("需要有效的时步范围和正的固定步长")
        previous_time = self.input_time(first - 1)
        if not np.isclose(previous_time, (first - 1) * dt, rtol=1e-8, atol=0):
            raise ValueError(f"时步 {first - 1} 的起始时间与固定步长不一致")
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="modela-prefetch") as worker:
            pending = worker.submit(load_pair, first, previous_time)
            try:
                for start in range(first, last + 1, 2):
                    inputs, targets = pending.result()
                    self._cache_frames(inputs, targets)
                    pending = None
                    for index in inputs:
                        if index == start + 1 and index < last:
                            pending = worker.submit(load_pair, index + 1, self._times[index])
                        yield index
            finally:
                if pending is not None:
                    if not pending.cancel():
                        self._cache_frames(*pending.result())

    def cache_prediction(self, folder, index: int, prediction: Tensor) -> Tensor:
        """保存独立的设备端已验收预测，按输出目录区分阶段与重叠窗口。"""
        import torch
        if prediction.shape != (1, len(self.global_ids), 4) or not torch.isfinite(prediction).all():
            raise ValueError("预测缓存需要有限的 [1,N,4] 场")
        cached = prediction.detach().to(self.coordinates).clone()
        self.prediction_cache.setdefault(Path(folder).resolve(), {})[index] = cached
        return cached

    def zero_initial(self) -> Tensor:
        return self.coordinates.new_zeros((1, len(self.global_ids), 4))

    def _frame(self, index: int, *, labels: bool, async_copy=False):
        sub, key, width = ("targets", "target", 4) if labels else ("inputs", "I", 1)
        path = self.folder / sub / f"{index}dt.mat"
        mat = _read(path, [key, "step_index", "time_s", "global_node_ids"])
        values = mat[key]
        if (mat["step_index"].item() != index or values.shape != (len(self.global_ids), width)
                or not np.array_equal(mat["global_node_ids"].ravel(), self.global_ids)):
            raise ValueError(f"{path} 的步号、形状或节点编号不匹配")
        time = mat["time_s"].item()
        if not np.isfinite(values).all() or not np.isfinite(time):
            raise ValueError(f"{path} 含无效数值")
        if async_copy:
            import torch
            host = torch.as_tensor(values, device="cpu", dtype=self.coordinates.dtype).pin_memory()
            value = host.to(self.coordinates.device, non_blocking=True)
        else:
            value = self.coordinates.new_tensor(values)
        return value.unsqueeze(0), time

    def read_input(self, index: int):
        """返回本步的激励 [1,N,1] 和时刻，坐标在 self.coordinates 中。"""
        if index not in self._inputs:
            self._inputs[index] = self._frame(index, labels=False)
        return self._inputs[index]

    def read_target(self, index: int):
        """监督与评价的独立入口，返回物理量标签和对应时间。"""
        if index not in self._targets:
            self._targets[index] = self._frame(index, labels=True)
        return self._targets[index]

    def prediction_inputs(self, indices: Iterable[int], *, include_time=False):
        for index in indices:
            forcing, time = self.read_input(index)
            yield index, forcing, forcing.new_tensor([time]) if include_time else None

    def model_inputs(self, index: int, previous: Tensor, *, include_time: bool = False) -> dict:
        """previous 使用物理单位；返回给 forward 的字典，只访问 inputs/。"""
        if previous.shape != (1, len(self.global_ids), 4):
            raise ValueError("历史场应为 [1,N,4]")
        forcing, time = self.read_input(index)
        return self.normalization.model_inputs(previous, forcing, self.coordinates,
                                               forcing.new_tensor([time]) if include_time else None)

    def decode_prediction(self, output: Tensor) -> Tensor:
        """推理时将 model(**model_inputs(...)) 的输出还原，再传给下一步。"""
        return self.normalization.decode_prediction(output)

    def training_steps(self, indices: Iterable[int], *, include_time: bool = False) -> Iterator[TrainingStep]:
        for index in indices:
            forcing, time = self.read_input(index)
            target, label_time = self.read_target(index)
            if time != label_time:
                raise ValueError(f"时步 {index} 的输入与监督时间不一致")
            previous_time = self.input_time(index - 1)
            dt = time - previous_time
            if dt <= 0 or not np.isfinite(dt):
                raise ValueError(f"时步 {index} 的时间增量无效")
            yield TrainingStep(forcing, target, forcing.new_tensor([time]) if include_time else None,
                               self.normalization, index, dt)


def conductor_steps(points, indices: Iterable[int], *, include_time: bool = False) -> Iterator[TrainingStep]:
    """原训练入口优先采用拆分数据；尚未生成时兼容旧的合并 MAT 格式。"""
    folder = points.folder / DEFAULT_FOLDER
    if folder.exists():
        split = SplitData(folder, dtype=points.coordinates.dtype, device=points.coordinates.device)
        if not np.array_equal(split.global_ids, points.global_ids.detach().cpu().numpy()):
            raise ValueError("拆分数据的导体编号与物理规则不一致")
        yield from split.training_steps(indices, include_time=include_time)
    else:
        normalization = ConductorNormalization.from_coordinates(points.coordinates)
        for index in indices:
            target, forcing, time = points.read_frame(index)
            yield TrainingStep(forcing, target, time if include_time else None, normalization, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    folder = args.output or args.source / DEFAULT_FOLDER
    generate(args.source, folder, args.steps)
    print(f"已核对 {args.steps} 个时步的独立输入和标签：{folder.resolve()}")

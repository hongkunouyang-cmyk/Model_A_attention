"""时步训练的逐行日志、预测文件和可恢复检查点。"""

from dataclasses import asdict
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

CHANNELS = ("Ax", "Ay", "Az", "phi")
WEAK_BOUNDARY_GROUPS = ("insulation_weak", "input_flux_weak", "contact_flux_weak")


def atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_prediction(path, index, time_s, global_ids, prediction):
    from scipy.io import savemat

    values = prediction.detach().cpu().numpy()
    ids = np.asarray(global_ids).reshape(-1)
    if values.shape != (1, len(ids), 4) or not np.isfinite(values).all():
        raise ValueError("导出预测须为有限的 [1,N,4]")
    if not np.issubdtype(ids.dtype, np.integer) or (ids <= 0).any() or (np.diff(ids) <= 0).any():
        raise ValueError("导出节点号须为升序正整数")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(path, dict(prediction=values[0], global_node_ids=ids[:, None],
                      columns=np.array(CHANNELS, dtype=object)[None, :],
                      step_index=index, time_s=time_s), do_compression=True)


def metric_columns(metrics):
    return {f"{name}_{channel}": value
            for name, values in metrics.items() for channel, value in zip(CHANNELS, values, strict=True)}


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    return value


class RunLog:
    """每次验收立即写盘，避免异常中断导致整步曲线丢失。"""

    def __init__(self, folder, log_every=50, *, test_folder=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.test_folder = self.folder if test_folder is None else Path(test_folder)
        if self.test_folder != self.folder:
            self.test_folder.mkdir(parents=True, exist_ok=False)
        self.log_every = log_every
        self.history = []
        self.boundary_note_shown = False
        self.step_initial = {}
        self.tests = []
        self.train_handle = (self.folder / "train_history.csv").open("x", newline="", encoding="utf-8")
        self.summary_handle = (self.folder / "train_step_summary.csv").open("x", newline="", encoding="utf-8")
        self.test_handle = (self.test_folder / "test_metrics.csv").open("x", newline="", encoding="utf-8")
        self.events = (self.folder / "events.jsonl").open("x", encoding="utf-8")
        self.writers = {}
        self.window_curves = {}

    def window_losses(self, windows, updates, phase, reports, *, gate=None):
        """每个窗口单独记录未加权损失。updates 表示测量时已完成的优化器更新次数。"""
        windows = tuple(sorted(windows))
        if len(windows) != 2 or not reports:
            return
        stem = "loss_" + "_".join(f"{first}-{last}" for first, last in windows)
        history = self.window_curves.setdefault(stem, [])
        path = self.folder / (stem + ".csv")
        with path.open("a", encoding="utf-8", newline="") as handle:
            for (first, last), (report, component_mse) in sorted(reports.items()):
                row = dict(updates=updates, phase=phase, first=first, last=last,
                           raw_total=report.total_loss, data=report.data_loss, pde=report.physics_loss,
                           boundary=report.boundary_loss, lambda_pde=report.physics_weight,
                           lambda_bc=report.boundary_weight)
                row.update(data_rmse=max(report.data_rmse), pde_rmse=report.physics_metric,
                           boundary_rmse=report.boundary_metric,
                           data_ok=None if gate is None else max(report.data_rmse) <= gate.data_rmse,
                           pde_ok=None if gate is None else report.physics_metric <= gate.physics_tolerance,
                           boundary_ok=None if gate is None else report.boundary_metric <= gate.boundary_tolerance)
                row.update({f"mse_data_{key}": value
                            for key, value in zip(CHANNELS, component_mse, strict=True)})
                row.update({f"mse_{key}": value for key, value in report.components.items()})
                writer = csv.DictWriter(handle, fieldnames=list(history[0] if history else row))
                if not history:
                    writer.writeheader()
                writer.writerow(row)
                history.append(row)
        if phase == "check" and (updates == 0 or updates % self.log_every == 0):
            self.plot_window_losses(stem)

    def plot_window_losses(self, stem):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.ticker import MaxNLocator

        history = self.window_curves[stem]
        groups = {}
        for r in history:
            groups.setdefault((r["first"], r["last"]), {}).setdefault(r["phase"], []).append(r)
        palette = ("#27659b", "#bd541c")
        main = ("raw_total", "data", "pde", "boundary")
        details = tuple(key for key in history[0] if key.startswith("mse_"))
        for suffix, fields in (("", main), ("_components", details)):
            if not fields:
                continue
            ncols = min(4 if suffix else 2, len(fields))
            nrows = math.ceil(len(fields) / ncols)
            fig, axes = plt.subplots(nrows, ncols, squeeze=False, sharex=True,
                                     figsize=(4.4 * ncols, 2.6 * nrows + 1.), layout="constrained")
            try:
                for ax, field in zip(axes.flat, fields):
                    for color, ((first, last), phases) in zip(palette, sorted(groups.items())):
                        for phase, rows in sorted(phases.items()):
                            values = [row[field] for row in rows]
                            check = phase == "check"
                            ax.plot([row["updates"] for row in rows], values, color=color,
                                    linestyle="none" if check else "-",
                                    marker="o" if check or len(rows) == 1 else None,
                                    markerfacecolor="none" if check else color, markersize=4,
                                    label=f"{first}-{last} {phase}")
                    ax.set_title(field.removeprefix("mse_"))
                    ax.set_yscale("symlog", linthresh=1e-12)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
                    ax.grid(alpha=.25)
                for ax in list(axes.flat)[len(fields):]:
                    ax.set_visible(False)
                handles, labels = axes.flat[0].get_legend_handles_labels()
                fig.legend(handles, labels, loc="outside upper center", ncol=max(1, len(labels)))
                fig.supxlabel("Completed optimizer updates within this window pair")
                fig.supylabel("Unweighted loss")
                fig.savefig(self.folder / (stem + suffix + ".png"), dpi=150)
            finally:
                plt.close(fig)

    def event(self, kind, **details):
        self.events.write(json.dumps(_clean({"event": kind, **details}), ensure_ascii=False,
                                    allow_nan=False) + "\n")
        self.events.flush()

    def _csv(self, name, handle, row):
        if name not in self.writers:
            self.writers[name] = csv.DictWriter(handle, fieldnames=list(row))
            self.writers[name].writeheader()
        self.writers[name].writerow(row)
        handle.flush()

    def progress(self, record):
        previous = self.history[-1] if self.history else None
        changed = previous is None or (record.index, record.stage, record.physics_weight, record.boundary_weight) != (
            previous.index, previous.stage, previous.physics_weight, previous.boundary_weight)
        self.history.append(record)
        self.step_initial.setdefault(record.index, record)
        row = {key: value for key, value in asdict(record).items()
               if key not in ("data_rmse", "physical_rmse", "relative_l2", "max_abs_error", "components")}
        row.update(metric_columns({name: getattr(record, name) for name in
                                   ("data_rmse", "physical_rmse", "relative_l2", "max_abs_error")}))
        row.update({f"loss_{key}": value for key, value in record.components.items()})
        if "interface_vector_relative_mse" in record.components:
            row["L_J"] = record.components["interface_vector_relative_mse"]
            row["weighted_J"] = record.components["weighted_interface_vector"]
            row["training_loss"] = (record.data_loss + record.physics_weight*record.physics_loss
                                    + record.boundary_weight*record.boundary_loss + row["weighted_J"])
            if "optimized_objective" in record.components:
                row["training_loss"] = record.components["optimized_objective"]
        self._csv("train", self.train_handle, row)
        if record.status != "training":
            initial = self.step_initial[record.index]
            summary = dict(row, initial_updates=initial.updates)
            for name in ("total_loss", "data_loss", "physics_loss", "boundary_loss"):
                summary["initial_" + name] = getattr(initial, name)
            self._csv("summary", self.summary_handle, summary)
            self.plot_step(record.index)
        if changed or record.updates % self.log_every == 0 or record.status != "training":
            print(f"train step={record.index} updates={record.updates} {record.status} "
                  f"stage={record.stage} lambda_pde={record.physics_weight:.4g} lambda_bc={record.boundary_weight:.4g} "
                  f"raw_total={record.total_loss:.5e} data={record.data_loss:.5e} "
                  f"pde={record.physics_loss} boundary={record.boundary_loss} "
                  f"normalized_RMSE={record.data_rmse} relative_L2={record.relative_l2} "
                  f"pde_RMSE={record.physics_metric} boundary_RMSE={record.boundary_metric} "
                  f"max_abs_error={record.max_abs_error}", flush=True)
            if record.components:
                print("  losses " + " ".join(
                    f"{name}={value:.5e}" for name, value in record.components.items()
                ), flush=True)
            if all(name in record.components for name in WEAK_BOUNDARY_GROUPS):
                if not self.boundary_note_shown:
                    note = ("boundary_loss 和 boundary_RMSE 只检查最终输出的定值和配对点值。"
                            "soft 模式直接计算预测残差，hard 模式在定值投影后计算残差。"
                            "配对项计算两侧之差。"
                            "绝缘、激励和接触通量的弱式残差计入 pde。"
                            "下列 RMSE 分别取本条记录中各组未加权 MSE 的平方根。")
                    print("  " + note, flush=True)
                    self.event("boundary_metric_definition", description=note)
                    self.boundary_note_shown = True
                weak_rmse = {name: math.sqrt(record.components[name]) for name in WEAK_BOUNDARY_GROUPS}
                print("  weak_boundary_RMSE " + " ".join(
                    f"{name}={value:.5e}" for name, value in weak_rmse.items()
                ), flush=True)
            self.event("training", **row)

    def test(self, index, time_s, metrics, **losses):
        row = dict(index=index, time_s=time_s, **metric_columns(metrics), **losses)
        self.tests.append(row)
        self._csv("test", self.test_handle, row)
        self.event("test", **row)
        print(f"test step={index} forward_calls=1 physical_RMSE={metrics['physical_rmse']} "
              f"relative_L2={metrics['relative_l2']}", flush=True)

    @staticmethod
    def _plot(rows, x, path, xlabel, *, step_starts=()):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.ticker import MaxNLocator

        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        for name, label in (("total_loss", "Unweighted total"), ("data_loss", "Data"),
                            ("physics_loss", "PDE"), ("boundary_loss", "Boundary")):
            values = [getattr(row, name) for row in rows]
            if all(value is not None for value in values):
                ax.plot(x, values, label=label, marker="o" if len(rows) == 1 else None)
        extra = (("weighted_interface_vector", "Weighted J loss"), ("optimized_objective", "Training loss"))
        for key, label in extra:
            if any(key in row.components for row in rows):
                ax.plot(x, [row.components.get(key, float("nan")) for row in rows], label=label, linestyle="--")
        if not step_starts:
            marker = next((i for i, row in enumerate(rows) if row.components.get("joint_active")), None)
            if marker is not None:
                ax.axvline(x[marker], linestyle=":", color="0.4", label="Joint handoff")
        if step_starts:
            ax.scatter([row.index for row in step_starts],
                       [row.total_loss for row in step_starts],
                       color="black", s=18, zorder=3, label="Initial unweighted total")
        # symlog 同时显示严格为零的边界误差及非零损失。
        ax.set(xlabel=xlabel, ylabel="Loss", yscale="symlog")
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
        ax.legend()
        fig.savefig(path, dpi=150)
        plt.close(fig)

    def plot_step(self, index):
        rows = [row for row in self.history if row.index == index]
        self._plot(rows, [row.updates for row in rows],
                   self.folder / f"loss_step_{index:05d}.png", f"Updates at time step {index}")

    def close(self):
        try:
            for stem in self.window_curves:
                self.plot_window_losses(stem)
            if self.history:
                self.plot_step(self.history[-1].index)
                counts = {row.index: row.updates for row in self.history}
                x = [row.index + 0.85 * row.updates / max(1, counts[row.index]) for row in self.history]
                self._plot(self.history, x, self.folder / "loss_all_steps.png",
                           "Time step (updates within each interval)",
                           step_starts=list(self.step_initial.values()))
            if self.tests:
                import matplotlib
                matplotlib.use("Agg")
                from matplotlib import pyplot as plt
                fig, axes = plt.subplots(2, 1, figsize=(9, 7), layout="constrained", sharex=True)
                for axis, name in zip(axes, ("physical_rmse", "relative_l2"), strict=True):
                    for channel in CHANNELS:
                        axis.plot([row["index"] for row in self.tests],
                                  [row[f"{name}_{channel}"] for row in self.tests], label=channel)
                    axis.set(ylabel=name)
                    axis.legend()
                    axis.grid(alpha=0.25)
                axes[-1].set_xlabel("Forecast time step")
                fig.savefig(self.test_folder / "test_rollout_errors.png", dpi=150)
                plt.close(fig)
        finally:
            for handle in (self.train_handle, self.summary_handle, self.test_handle, self.events):
                handle.close()

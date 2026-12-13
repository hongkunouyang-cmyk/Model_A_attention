"""训练与冻结测试均完成以后，合并真实轨迹并复核首步的尖峰口径。"""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parent
RAW = ("total_loss", "data_loss", "physics_loss", "boundary_loss")


def inside(path):
    resolved = (ROOT / path).resolve()
    resolved.relative_to(ROOT)
    return resolved


def segments(folder, seen=None):
    """按恢复点截断旧轨迹，包括交接时刻。重复的一轮以恢复后的重新评估为准。"""
    import torch

    seen = set() if seen is None else seen
    if folder in seen:
        raise ValueError(f"重复的续训目录 {folder}")
    seen.add(folder)
    cfg = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
    parts = []
    if cfg.get("resume"):
        ck = inside(cfg["resume"])
        s = torch.load(ck, map_location="cpu", weights_only=True)
        lim = (int(s.get("pending_step") or s["step"]), int(s.get("pending_updates", s["updates"])))
        if s.get("pair_cursor") is not None:
            lim = (int(s["step"]), float("inf"))
        hist = ck.parent/"train_history.csv"
        source = ck.parent.parent
        if (source/"config.json").is_file() and hist.parent.name == "train":
            parts = segments(source, seen)
        elif hist.is_file():
            parts = [(hist, lim)]
        else:
            raise FileNotFoundError(f"缺少恢复点的逐轮训练记录 {hist}")
        parts = [(path, min(limit, lim) if limit else lim) for path, limit in parts]
    parts.append((folder/"train"/"train_history.csv", None))
    return parts


def window_histories(run):
    """沿双窗检查点复原每一个真实更新。同一恢复点用恢复后的重新评估替换。"""
    import torch

    folders = []
    seen = set()
    folder, cutoff = run, None
    while folder not in seen:
        seen.add(folder)
        folders.append((folder,cutoff))
        cfg = json.loads((folder/"config.json").read_text(encoding="utf-8-sig"))
        if not cfg.get("resume"):
            break
        checkpoint = inside(cfg["resume"])
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        cursor = state.get("pair_cursor")
        if cursor is None:
            break
        if cursor.get("accepted_pair") is None:
            limit = int(cursor["pair_index"])+1,int(cursor["updates"])
        else:
            limit = int(cursor["accepted_pair"]),float("inf")
        cutoff = min(cutoff,limit) if cutoff is not None else limit
        folder = checkpoint.parent.parent
    else:
        raise ValueError("双窗检查点的恢复链存在循环")
    tracks, locations = {}, {}
    for folder,cutoff in reversed(folders):
        for path in sorted((folder/"train"/"window_pairs").glob("pair_*/per_step_history.csv")):
            pair = int(path.parent.name.split("_")[1])
            if cutoff is not None and pair>cutoff[0]:
                continue
            locations.setdefault(pair,[]).append(path.parent)
            with path.open(encoding="utf-8-sig",newline="") as handle:
                for r in csv.DictReader(handle):
                    update = int(r["update"])
                    if cutoff is not None and (pair,update)>cutoff:
                        break
                    key = int(r["start"]),int(r["stop"]),int(r["step"])
                    point = (update,int(r["active"]),*(float(r[k]) for k in RAW),float(r["L_J"]),
                             float(r["weighted_J"]),float(r["training_loss"]),float(r["max_data_rmse"]),
                             float(r["pde_rmse"]),float(r["boundary_rmse"]),"window")
                    tracks.setdefault(pair,{}).setdefault(key,{})[update] = point
    return tracks,locations


def training_rows(parts):
    for path, limit in parts:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                index, update = int(row["index"]), int(row["updates"])
                if limit and (index, update) > limit:
                    break
                data, pde, bc = (float(row[k]) for k in RAW[1:])
                j = float(row["loss_interface_vector_relative_mse"])
                weighted_j = float(row["loss_weighted_interface_vector"])
                fitted_data = float(row.get("loss_optimized_data_loss") or data)
                if row.get("loss_data_weight_Ax"):
                    fields = ("Ax", "Ay", "Az", "phi")
                    reconstructed = sum(float(row["loss_data_weight_"+name]) * float(row["data_rmse_"+name])**2 for name in fields)
                    if not np.isclose(reconstructed, fitted_data, rtol=6e-7, atol=1e-15):
                        raise ValueError(f"逐分量权重与训练数据损失不一致 {path}，步 {index} 更新 {update}")
                repair_penalty = float(row.get("loss_joint_repair_penalty") or 0.)
                objective = fitted_data + pde*float(row["physics_weight"]) + bc*float(row["boundary_weight"]) + weighted_j + repair_penalty
                if row.get("training_loss") and not np.isclose(objective, float(row["training_loss"]), rtol=1e-9, atol=1e-15):
                    raise ValueError(f"训练总损失与分项不一致 {path}，步 {index} 更新 {update}")
                active = bool(int(float(row.get("loss_joint_active", row["stage"] == "full"))))
                yield index, (update, active, *(float(row[k]) for k in RAW), j, weighted_j, objective,
                    max(float(row["data_rmse_"+k]) for k in ("Ax","Ay","Az","phi")),
                    float(row["physics_metric"]), float(row["boundary_metric"]), row["status"])


def measure(series, updates, start):
    points = find_peaks(series)[0]
    if len(series)>1 and series[-1]>series[-2]:
        points = np.append(points,len(series)-1)
    median = np.full(len(series), np.nan)
    if len(series)>40:
        median[40:] = np.median(sliding_window_view(series,40)[:-1],axis=1)
    hit = points[(points>=40) & (points>=start)]
    ratio = series[hit]/np.maximum(median[hit],1e-30)
    values = series[start:]
    adjacent = np.flatnonzero((np.arange(len(series))>=start) & (np.arange(len(series))>0))
    # 交接当次单列。阶段内的相邻比与40次中位数只比较同一目标下的真实评估。
    pairs=np.flatnonzero((values[:-1]>0)&(values[1:]>values[:-1]))+1
    ratios=values[pairs]/values[pairs-1]
    peak_at=int(pairs[np.argmax(ratios)]) if len(ratios) else None
    positive_jumps=np.maximum(np.diff(values),0.)
    largest=int(np.argmax(positive_jumps))+1 if len(positive_jumps) and positive_jumps.max()>0 else None
    inner=hit[hit>=start+40]
    same_phase=series[inner]/np.maximum(median[inner],1e-30)
    return dict(samples=len(values), comparable_samples=max(0,len(series)-max(40,start)),
        entry_previous=float(series[start-1]) if start else None,entry_loss=float(values[0]),
        entry_ratio=float(values[0]/series[start-1]) if start and series[start-1]>0 else None,
        within_phase_40_samples=max(0,len(values)-40),
        within_phase_peaks_2x=int((same_phase>=2.).sum()),within_phase_peaks_10x=int((same_phase>=10.).sum()),
        within_phase_ratio_40_max=float(same_phase.max()) if len(same_phase) else None,
        within_phase_max_rise_ratio=float(ratios.max()) if len(ratios) else None,
        within_phase_rise_update=int(updates[start+peak_at]) if peak_at is not None else None,
        preceding_loss=float(values[peak_at-1]) if peak_at is not None else None,
        increased_loss=float(values[peak_at]) if peak_at is not None else None,
        within_phase_max_rise_absolute=float(positive_jumps[largest-1]) if largest is not None else 0.,
        within_phase_absolute_rise_update=int(updates[start+largest]) if largest is not None else None,
        within_phase_zero_to_positive=int(((values[:-1]==0)&(values[1:]>0)).sum()),
        peaks_2x=int((ratio>=2).sum()), peaks_10x=int((ratio>=10).sum()),
        largest_local_multiple=float(ratio.max()) if len(ratio) else None,
        worst_peak_update=int(updates[hit[ratio.argmax()]]) if len(hit) else None,
        max_adjacent_ratio=float(np.max(series[adjacent]/np.maximum(series[adjacent-1],1e-30))) if len(adjacent) else None,
        max_loss=float(values.max()), final_loss=float(series[-1]))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def audit_trace(scope, index, rows, folder, findings):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    a=np.asarray([r[:-1] for r in rows],dtype=np.float64)
    updates=a[:,0].astype(int)
    if updates[0]!=0 or np.any(np.diff(updates)!=1) or not np.isfinite(a).all():
        raise ValueError(f"{scope}/{index} 的原始训练轨迹存在空缺或非有限值")
    active=np.flatnonzero(a[:,1])
    if not len(active):
        raise ValueError(f"{scope}/{index} 没有记录联合交接")
    start=int(active[0])
    metrics=(*RAW,"L_J","weighted_J","training_loss")
    series={name:a[:,col] for col,name in enumerate(metrics,2)}
    fixed = a[:,3] + a[:,1]*(a[:,4]+a[:,5]) + a[:,7]
    series["first_step_objective"] = fixed
    raw_peaks = 0
    if findings is not None:
        if start:
            for name,values in series.items():
                findings.append(dict(scope=scope,step=index,phase="before_handoff",handoff=int(updates[start]),
                    metric=name,**measure(values[:start],updates[:start],0)))
        for name,values in series.items():
            observed=measure(values,updates,start)
            findings.append(dict(scope=scope,step=index,phase="after_handoff",handoff=int(updates[start]),
                                 metric=name,**observed))
            if name in RAW:
                raw_peaks+=observed["peaks_2x"]
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/f"loss_step_{index:05d}.csv").open("w",encoding="utf-8-sig",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(("updates","joint_active",*metrics,"max_data_rmse","pde_rmse","boundary_rmse","status","first_step_objective"))
        writer.writerows((*row,float(value)) for row,value in zip(rows,fixed,strict=True))
    fig,axes=plt.subplots(1,2,figsize=(11.8,4),layout="constrained")
    for ax,offset,title in zip(axes,(0,start),("All recorded updates","From joint handoff"),strict=True):
        for name,values in series.items():
            ax.plot(updates[offset:],values[offset:],label=name,lw=1.4 if name=="first_step_objective" else 1,
                    ls="--" if name=="first_step_objective" else "-")
        ax.axvline(updates[start],ls=":",color=".45",lw=1)
        ax.set(title=title,xlabel="Completed parameter updates",ylabel="Loss")
        ax.set_yscale("symlog",linthresh=1e-12)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7,ncol=2)
    fig.suptitle(f"{scope} | step {index}")
    fig.savefig(folder/f"loss_step_{index:05d}.png",dpi=140)
    plt.close(fig)
    if findings is None:
        return
    return dict(scope=scope,step=index,updates=int(updates[-1]),handoff=int(updates[start]),
        data_rmse_max=float(a[-1,9]),pde_rmse=float(a[-1,10]),boundary_rmse=float(a[-1,11]),
        L_J=float(a[-1,6]), weighted_J=float(a[-1,7]), training_loss=float(a[-1,8]),
        first_step_objective=float(fixed[-1]),raw_curve_peak_count_2x=raw_peaks)


def save_resumed_step_curve(run, index):
    """续训步验收时直接保存合并的全程实测曲线，尖峰统计留待整个训练完成。"""
    run = inside(run)
    trajectory = {}
    for physical, row in training_rows(segments(run)):
        if physical > index:
            break
        if physical == index:
            trajectory[row[0]] = row
    points = [trajectory[key] for key in sorted(trajectory)]
    if not points or points[-1][-1] != "accepted":
        raise ValueError(f"第 {index} 时步尚未正式验收")
    audit_trace("single",index,points,run/"train"/"complete_loss",None)


def verify_prediction(path, index, dt, global_ids):
    from scipy.io import loadmat

    values = loadmat(path, squeeze_me=True,
        variable_names=["prediction", "step_index", "time_s", "columns", "global_node_ids"])
    field = values["prediction"]
    if (field.shape != (len(global_ids), 4) or not np.isfinite(field).all() or
            int(values["step_index"]) != index or not np.isclose(values["time_s"], index*dt, rtol=1e-8) or
            not np.array_equal(values["global_node_ids"],global_ids) or
            list(values["columns"]) != ["Ax","Ay","Az","phi"]):
        raise ValueError(f"原始预测场、网格或时间不匹配 {path}")
    return {"prediction_file":str(path.relative_to(ROOT)), "node_count":len(global_ids)}


def audit(run):
    run=inside(run)
    cfg=json.loads((run/"config.json").read_text(encoding="utf-8-sig"))
    test=json.loads((run/"test"/"test_summary.json").read_text(encoding="utf-8"))
    end,total=cfg["train_steps"],cfg["total_steps"]
    import torch
    final_state = torch.load(run/"train"/"model_final.pt",map_location="cpu",weights_only=True)
    dt, global_ids = float(final_state["dt"]), np.asarray(final_state["global_node_ids"])
    last_train_field = final_state["field"].detach().cpu()
    del final_state
    if not test["weights_unchanged"] or test["test_steps"]!=total-end:
        raise ValueError("冻结测试尚未完整结束")
    report=run/"analysis"
    report.mkdir(exist_ok=True)
    parts=segments(run)
    findings,steps=[],[]
    for index, group in groupby(training_rows(parts),key=lambda item:item[0]):
        trajectory={}
        for _, row in group:
            trajectory[row[0]]=row
        rows=list(trajectory.values())
        if rows[-1][-1]!="accepted":
            raise ValueError(f"第 {index} 步缺少验收记录")
        summary=audit_trace("single",index,rows,report/"single_loss",findings)
        filename=f"train_{index:05d}.mat"
        folders=[run/"train"/"predictions"]+[path.parent/"predictions" for path,_ in reversed(parts)]
        prediction=next(f/filename for f in folders if (f/filename).is_file())
        summary.update(verify_prediction(prediction,index,dt,global_ids))
        summary["previous_field"] = steps[-1]["prediction_file"] if steps else "zero initial field"
        steps.append(summary)
    if [row["step"] for row in steps]!=list(range(1,end+1)):
        raise ValueError("单步训练未覆盖完整时段")
    window_checks=[]
    if cfg.get("global_rollout_updates"):
        pairs,locations = window_histories(run)
        if not pairs:
            raise ValueError("缺少双窗逐位置的训练轨迹")
        for pair,tracks in sorted(pairs.items()):
            if len(tracks)!=30:
                raise ValueError(f"第 {pair} 组应覆盖两个独立的 15 步窗口")
            for (first,last,index),records in sorted(tracks.items()):
                rows = [records[k] for k in sorted(records)]
                scope=f"{first}-{last}"
                summary=audit_trace(scope,index,rows,report/"window_loss"/scope,findings)
                suffix=Path(f"window_{scope}")/"predictions"/f"train_{index:05d}.mat"
                prediction=next(f/suffix for f in reversed(locations[pair]) if (f/suffix).is_file())
                summary.update(verify_prediction(prediction,index,dt,global_ids))
                if index == first:
                    summary["previous_field"] = steps[first-2]["prediction_file"] if first>1 else "zero initial field"
                else:
                    summary["previous_field"] = str((prediction.parent/f"train_{index-1:05d}.mat").relative_to(ROOT))
                window_checks.append(summary)
    from scipy.io import loadmat
    from modela_generate_data import SplitData
    from modela_transient_interface import TransientInterfaceCurrent
    data=SplitData(inside(cfg["source"])/"modela_split_data", device="cpu")
    current_loss=TransientInterfaceCurrent(inside(cfg["step1_interface_operator"]),data,dt,
                                cfg["step1_interface_weight"],.0025,cfg["joint_readout_controls"])
    def saved_field(relative):
        return torch.from_numpy(loadmat(inside(relative),variable_names=["prediction"])["prediction"]).unsqueeze(0)
    all_trained=steps+window_checks
    scale=last_train_field.new_tensor(cfg["field_scales"])
    with torch.no_grad():
        for item in all_trained:
            index=item["step"]
            field=saved_field(item["prediction_file"])
            history=(torch.zeros_like(field) if item["previous_field"]=="zero initial field"
                     else saved_field(item["previous_field"]))
            observed=current_loss.window_loss(index,field,history).item()
            data_max=((field-data.read_target(index)[0])/scale).square().mean((0,1)).sqrt().max().item()
            item["exported_L_J"]=observed
            item["exported_J_abs_difference"]=abs(observed-item["L_J"])
            item["exported_data_rmse_max"]=data_max
            item["exported_data_abs_difference"]=abs(data_max-item["data_rmse_max"])
    previous=last_train_field
    previous_path=window_checks[-1]["prediction_file"] if window_checks else steps[-1]["prediction_file"]
    if not torch.equal(previous,saved_field(previous_path)):
        raise ValueError("冻结预测的初态与已验收的最后一帧原始输出不一致")
    frozen=[]
    with (run/"test"/"test_metrics.csv").open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            index=int(row["index"])
            path=run/"test"/"predictions"/f"test_{index:05d}.mat"
            checked=verify_prediction(path,index,dt,global_ids)
            prediction=torch.from_numpy(loadmat(path,variable_names=["prediction"])["prediction"]).unsqueeze(0)
            with torch.no_grad():
                j=current_loss.window_loss(index,prediction,previous).item()
                target=data.read_target(index)[0]
                scale=prediction.new_tensor(cfg["field_scales"])
                data_loss=((prediction-target)/scale).square().mean().item()
            weighted=current_loss.coefficient*j
            total_loss=data_loss+float(row["pde_loss"])+float(row["boundary_loss"])+weighted
            frozen.append(dict(step=index,data_rmse=row["data_rmse"],pde_rmse=row["pde_rmse"],
                boundary_rmse=row["boundary_rmse"],L_J=j,weighted_J=weighted,evaluation_loss=total_loss,
                previous_field=previous_path,**checked))
            previous,previous_path=prediction,checked["prediction_file"]
    if [s["step"] for s in frozen]!=list(range(end+1,total+1)):
        raise ValueError("冻结段逐时步预测不完整")
    write_csv(report/"single_steps.csv",steps)
    write_csv(report/"window_positions.csv",window_checks)
    write_csv(report/"spikes_by_curve.csv",findings)
    write_csv(report/"frozen_steps.csv",frozen)
    stats=dict(accepted_single_steps=len(steps),window_positions=len(window_checks),frozen_steps=len(frozen),
        frozen_thresholds_passed=test["all_thresholds_passed"],actual_training_history=[str(p) for p,_ in parts],
        exported_J_max_abs_difference=max(r["exported_J_abs_difference"] for r in all_trained),
        exported_data_max_abs_difference=max(r["exported_data_abs_difference"] for r in all_trained),
        exported_J_numeric_mismatches=sum(not np.isclose(r["L_J"],r["exported_L_J"],rtol=2e-5,atol=1e-10) for r in all_trained),
        frozen_starts_from_exported_training_prediction=True,
        posthandoff_raw_curves_with_2x_peaks=sum(r["metric"] in RAW and r["phase"]=="after_handoff" and r["peaks_2x"]>0 for r in findings),
        curves_with_fewer_than_40_reference_updates=sum(r["comparable_samples"]==0 for r in findings),
        within_joint_raw_curves_with_2x_peaks=sum(r["metric"] in RAW and r["phase"]=="after_handoff"
            and r["within_phase_peaks_2x"]>0 for r in findings),
        within_joint_raw_curves_with_10x_peaks=sum(r["metric"] in RAW and r["phase"]=="after_handoff"
            and r["within_phase_peaks_10x"]>0 for r in findings))
    temp=report/"summary.tmp"
    temp.write_text(json.dumps(stats,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(report/"summary.json")
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    audit(parser.parse_args().run)

"""单网络的双窗口联合损失、逐帧交接和带阻尼的共享输出层更新。"""
import csv
import math

import torch

from modela_physics import StepContext
from modela_train import (StepNotAccepted, StepProgress, _loss_terms, data_gate_split, data_objective,
                          field_metrics, gate_channel_weights, guarded_adam_step, realign_adam_first_moment)
from modela_joint_readout import set_linear_precision


class PairedRollout:
    def __init__(self, model, data, physics, interface, frames, windows, seeds, forcings, truncate):
        self.model, self.data, self.physics, self.interface = model, data, physics, interface
        self.frames, self.windows = frames, tuple(windows)
        self.seeds, self.forcings, self.truncate = seeds, forcings, truncate
        self.scale = data.normalization.field_reference(data.coordinates)
        self.head = model.blocks[-1].ln_mlp2[-1]
        self.data_weights = {}
        self.last_joint_reductions = 0
        self.gate = None
        self.last_profiled_body_lr = 0.

    def evaluate(self, active, *, backward=False, features=False, phase=None, profile_masks=None, observe=None):
        rows, traces = {}, {}
        gram = None
        count = sum(stop-start+1 for start, stop in self.windows)

        def collect(_, args):
            nonlocal gram
            if not contributes:
                return
            h = args[0][0].detach().double()
            h = torch.cat((h, torch.ones_like(h[:, :1])), dim=1)
            local = (h.T @ h) / (len(h) * count)
            gram = local if gram is None else gram + local

        hook = self.head.register_forward_pre_hook(collect) if features else None
        try:
            with torch.set_grad_enabled(backward):
                for start, stop in self.windows:
                    previous, force = self.seeds[start-1], self.forcings[start]
                    scaled, chunk = None, []
                    trace = {}
                    for index in range(start, stop+1):
                        enabled = (start, index) in active
                        contributes = phase is None or (phase == "joint" and enabled) or (phase == "data" and not enabled)
                        frame = self.frames[index]
                        ctx = StepContext(index, previous, frame.forcing, self.data.coordinates,
                                          dt=frame.dt, previous_forcing=force)
                        scaled, predicted, mse, term = _loss_terms(
                            self.model, ctx, self.data.normalization, scaled, frame.target, slice(None),
                            self.scale, self.physics)
                        if observe is not None:
                            observe((start,index),predicted)
                        j = self.interface.window_loss(index, predicted, previous)
                        loss = data_objective(mse, self.data_weights.get((start, index)))
                        if enabled:
                            loss = loss + term.loss + term.boundary_loss + self.interface.coefficient*j
                        if profile_masks is not None:
                            loss = mse[profile_masks[start,index]].sum()
                        if self.gate is None:
                            penalty = j.new_zeros(())
                        else:
                            from modela_constrained_readout import violation_penalty
                            with torch.no_grad():
                                penalty = violation_penalty(mse, term, self.physics, self.gate)
                        values = torch.stack((*mse.detach().unbind(), term.loss.detach(), term.metric.detach(),
                                              term.boundary_loss.detach(), term.boundary_metric.detach(), j.detach(), penalty))
                        rows[start, index] = values
                        trace[index] = predicted.detach()
                        if backward:
                            if contributes:
                                chunk.append(loss)
                            if (index-start+1) % self.truncate == 0 or index == stop:
                                if chunk:
                                    (torch.stack(chunk).sum()/count).backward()
                                    chunk.clear()
                                scaled, predicted = scaled.detach(), predicted.detach()
                        previous, force = predicted, frame.forcing
                    traces[start, stop] = trace
        finally:
            if hook is not None:
                hook.remove()
        return rows, traces, gram

    def objective_components(self, rows, active):
        terms = [torch.stack((data_objective(v[:4], self.data_weights.get(k)), v[4], v[6], self.interface.coefficient*v[8]))
                 * v.new_tensor([1., float(k in active), float(k in active), float(k in active)])
                 for k, v in rows.items()]
        return torch.stack(terms).mean(0)

    @torch.no_grad()
    def directional_energy(self, old, trial, active):
        terms = []
        for (start, stop), fields in old.items():
            previous = torch.zeros_like(self.seeds[start-1])
            for index in range(start, stop+1):
                delta = trial[start, stop][index] - fields[index]
                mse = (delta/self.scale).double().square().mean(dim=(0, 1))
                energy = data_objective(mse, self.data_weights.get((start, index)))
                if (start, index) in active:
                    frame = self.frames[index]
                    ctx = StepContext(index, previous, torch.zeros_like(frame.forcing),
                                      self.data.coordinates, dt=frame.dt)
                    term = self.physics(delta, ctx)
                    interface = self.interface
                    j_delta = interface.predicted_current(delta, previous)[interface.fit_mask]
                    j_energy = (j_delta*interface.edge_root_weight[:, None]).square().mean()
                    energy = (energy + term.loss + term.boundary_loss
                              + interface.coefficient*j_energy/interface.reference_energy(index))
                terms.append(energy)
                previous = delta
        return torch.stack(terms).mean().item()

    def data_adam_proposal(self, active, optimizer, data_lr, flags, *, realign=False):
        """未交接位置的数据损失对完整网络提出 Adam 步，供两窗联合验算。"""
        for parameter, flag in zip(self.model.parameters(), flags, strict=True):
            parameter.requires_grad_(flag)
        self.model.zero_grad(set_to_none=True)
        self.evaluate(active, backward=True, phase="data")
        trainable = [p for p in self.model.parameters() if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
        # 在副本上计算与原优化器相同的步和动量；只有共享候选被接受才提交动量。
        copies, groups = [], []
        for group in optimizer.param_groups:
            selected = [p for p in group["params"] if p.grad is not None]
            if not selected:
                continue
            clones = [p.detach().clone().requires_grad_(True) for p in selected]
            settings = {k: v for k, v in group.items() if k != "params"}
            groups.append(dict(settings, params=clones, lr=data_lr))
            copies.extend(zip(selected, clones, strict=True))
        if not copies:
            return []
        shadow = torch.optim.Adam(groups)
        for original, replica in copies:
            replica.grad = original.grad.detach()
            if original in optimizer.state:
                shadow.state[replica] = {k: v.clone() if torch.is_tensor(v) else v
                                         for k, v in optimizer.state[original].items()}
        if realign:
            realign_adam_first_moment(shadow)
        shadow.step()
        proposals = [(p, p.detach().clone(), q.detach()-p.detach(), shadow.state[q]) for p,q in copies]
        self.model.zero_grad(set_to_none=True)
        return proposals

    def data_readout_layer(self):
        if getattr(self.model,"modela_mesh_conditioned",False):
            return self.model.blocks[-1].ln_mlp1[1].layers[-1]
        return self.head

    @torch.no_grad()
    def cold_native_readout(self, active):
        """对尚未交接的位置累计数据损失方程，两窗遍历结束后才形成一个共享权重候选。"""
        block=self.model.blocks[-1]
        layer,norm,head=block.ln_mlp1[1].layers[-1],block.ln_mlp2[0],self.head
        width,channels=layer.in_features+1,len(self.scale)
        gram=layer.weight.new_zeros((channels,width,width),dtype=torch.float64)
        rhs=layer.weight.new_zeros((channels,width),dtype=torch.float64)
        captured={}
        def remember_hidden(_,args):
            captured["h"]=args[0][0].detach()
        def remember_scale(_,args):
            x=args[0][0].detach().double()
            captured["inverse"]=(x.var(1,unbiased=False,keepdim=True)+norm.eps).rsqrt()
        def collect(key,field):
            if key in active:
                return
            h=captured["h"].double()
            h=torch.cat((h,torch.ones_like(h[:,:1])),1)*captured["inverse"]
            gap=((self.frames[key[1]].target.double()-field.double())/self.scale.double())[0]
            shares=self.data_weights.get(key,torch.ones_like(self.scale)/channels).double()
            gram.add_(shares[:,None,None]*(h.T@h/len(h)))
            rhs.add_(shares[:,None]*(gap.T@h/len(h)))
        hooks=[layer.register_forward_pre_hook(remember_hidden),norm.register_forward_pre_hook(remember_scale)]
        try:
            self.evaluate(active,observe=collect)
        finally:
            for hook in hooks:
                hook.remove()
        eig,axes=torch.linalg.eigh(gram)
        keep=eig>eig[:,-1:]*max(width*torch.finfo(eig.dtype).eps,5e-7**2)
        coords=(axes.transpose(1,2)@rhs.unsqueeze(2)).squeeze(2)
        coords=torch.where(keep,coords/eig.clamp_min(torch.finfo(eig.dtype).tiny),0.)
        theta=(axes@coords.unsqueeze(2)).squeeze(2)
        if getattr(self.model,"modela_mesh_levels",1)>=2:
            from modela_multilevel import pair_inverse
            move=pair_inverse(self.model)@theta
            change=move.new_zeros((layer.out_features,width))
            change[11:15]=move
            change[15:19]=-move
            return change
        readout=head.weight.double()*norm.weight.double()
        return torch.linalg.pinv(readout-readout.mean(1,keepdim=True))@theta

    @torch.no_grad()
    def cold_readout(self, active):
        if getattr(self.model,"modela_mesh_conditioned",False):
            return self.cold_native_readout(active)
        from modela_data_readout import readout_direction
        captured = []
        hook = self.head.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
        try:
            _, traces, _ = self.evaluate(active)
        finally:
            hook.remove()
        samples = []
        order = iter(captured)
        for start, stop in self.windows:
            for index in range(start, stop+1):
                features = next(order)
                if (start, index) not in active:
                    predicted = traces[start, stop][index]
                    residual = (self.frames[index].target.double()-predicted.double())/self.scale.double()
                    shares = self.data_weights.get((start, index), torch.ones_like(self.scale)/len(self.scale))
                    samples.append((features, residual, shares))
        return readout_direction(self.head, samples)

    def with_data_readout(self, active, proposals):
        direction = self.cold_readout(active)
        layer = self.data_readout_layer()
        adjusted = [(p,origin,d,state) for p,origin,d,state in proposals
                    if p is not layer.weight and p is not layer.bias]
        adjusted.extend(((layer.weight,layer.weight.detach().clone(),direction[:,:-1],None),
                         (layer.bias,layer.bias.detach().clone(),direction[:,-1],None)))
        return adjusted

    @torch.no_grad()
    def field_records(self, active, traces=None):
        from modela_constrained_readout import FieldRecord
        if traces is None:
            _, traces, _ = self.evaluate(active)
        records = []
        for start, stop in self.windows:
            for index in range(start, stop+1):
                frame = self.frames[index]
                previous = self.seeds[start-1] if index == start else traces[start,stop][index-1]
                forcing = self.forcings[start] if index == start else self.frames[index-1].forcing
                ctx = StepContext(index,previous,frame.forcing,self.data.coordinates,dt=frame.dt,previous_forcing=forcing)
                records.append(FieldRecord(index,ctx,frame.target,traces[start,stop][index],
                    None if index == start else len(records)-1, (start,index) in active, self.data_weights.get((start,index))))
        return records

    def expanded_update(self, active, gate, controls, optimizer, rates, recalibrate=None):
        spec = getattr(self.model,"modela_conditional_readout",None)
        if spec:
            if getattr(self,"limited_spatial_spec",None) is spec and recalibrate is not None:
                recovered = recalibrate()
                if recovered is not None:
                    self.last_profiled_body_lr=0.
                    return 1.,recovered["change"],recovered["size"]*(len(self.model.blocks)-1)
            from modela_window_feedback import refine_conditioned_pair
            result=refine_conditioned_pair(self,optimizer,active,gate,controls)
            if result is not None:
                self.last_profiled_body_lr=0.
                return result["fraction"],result["change"],result["rank"]
            if recalibrate is not None:
                recovered=recalibrate()
                if recovered is not None:
                    self.last_profiled_body_lr=0.
                    return 1.,recovered["change"],recovered["size"]*(len(self.model.blocks)-1)
        from modela_constrained_readout import SharedHeadCorrection
        from modela_profiled_update import balance_history, capture_basis, profiled_body_step
        make_records = lambda: self.field_records(active)
        records, basis = capture_basis(self.head,make_records)
        correction = SharedHeadCorrection(records,self.physics,self.interface,self.scale,gate,basis)
        rollout = lambda: [r.field for r in make_records()]
        fraction,change = correction.feasible_step(self.head,rollout,controls)
        if not fraction:
            fraction,change = correction.update(self.head,rollout,controls)
        self.last_profiled_body_lr = 0.
        rank = correction.transform.shape[1]
        if fraction:
            return fraction,change,rank
        del correction,records,basis
        keys = [(start,i) for start,stop in self.windows for i in range(start,stop+1)]

        def body_gradient(bad):
            masks = dict(zip(keys,bad,strict=True)) if bad.any() else None
            self.evaluate(active,backward=True,profile_masks=masks)

        from modela_native_mlp_update import correct_last_mlp
        result = correct_last_mlp(self.model,optimizer,make_records,self.physics,self.interface,self.scale,gate,controls)
        if result is None:
            result = balance_history(self.model,optimizer,make_records,self.physics,self.interface,self.scale,gate,controls)
        if result is None:
            result = profiled_body_step(self.model,optimizer,make_records,body_gradient,self.physics,self.interface,
                                        self.scale,gate,controls,rates)
        if result is None:
            return 0.,0.,rank
        self.last_profiled_body_lr = result["lr"]
        return result["fraction"],result["change"],result["rank"]

    def damped_update(self, active, base, trace, controls, common, data_updates=(), *, include_cold=False):
        # 已交接位置的联合项生成阻尼末层方向。未交接位置的 Adam 方向在同一候选中叠加。
        self.model.zero_grad(set_to_none=True)
        _, _, gram = self.evaluate(active, backward=True, features=True, phase=None if include_cold else "joint")
        head = self.head
        gradient = torch.cat((head.weight.grad.double(), head.bias.grad.double()[:, None]), dim=1)
        with torch.no_grad():
            eig, axes = torch.linalg.eigh(gram)
            penalty = controls["damping"]
            direction = -((gradient @ axes) / (.5*eig.clamp_min(0) + penalty)) @ axes.T
            length = direction.square().sum().item()
            if not math.isfinite(length) or (length == 0 and not data_updates):
                raise StepNotAccepted("双窗口联合梯度未给出有限的输出层方向")
            original = torch.cat((head.weight.clone(), head.bias[:, None].clone()), dim=1)
            combined_head = direction.clone()
            backbone = []
            for parameter, origin, delta, _ in data_updates:
                if parameter is head.weight:
                    combined_head[:, :-1].add_(delta, alpha=1/controls["relax"])
                elif parameter is head.bias:
                    combined_head[:, -1].add_(delta, alpha=1/controls["relax"])
                else:
                    backbone.append((parameter, origin, delta))

            def propose(fraction):
                for parameter, origin, delta in backbone:
                    parameter.copy_(origin).add_(delta, alpha=fraction/controls["relax"])
                changed = original + combined_head*fraction
                head.weight.copy_(changed[:, :-1])
                head.bias.copy_(changed[:, -1])
            # 初始探针的归一化输出 RMS 约为当前数据残差的十分之一。
            power = ((combined_head @ gram)*combined_head).sum().clamp_min(1e-30).item()/4
            eps = min(1., max(1e-10, .1 * math.sqrt(max(base[0].item(), 1e-16)/power)))
            committed = False
            self.last_joint_reductions = 0
            try:
                for _ in range(12):
                    propose(eps)
                    try:
                        rows, test, _ = self.evaluate(active)
                        measured = self.objective_components(rows, active)
                        curvature = self.directional_energy(trace, test, active)
                        # 对线性残差，L(trial)-L(base)-||delta_r||² 正是方向的一阶项。
                        slope = (measured-base).sum().item() - curvature
                        if math.isfinite(slope) and slope < 0:
                            break
                    except FloatingPointError:
                        pass
                    self.last_joint_reductions += 1
                    eps *= .25
                else:
                    raise StepNotAccepted("双窗真实滚动未确认截断梯度的下降方向")
                fraction = min(1., -slope*eps / max(2*curvature + penalty*length*eps*eps, 1e-40))
                fraction *= controls["relax"]
                for _ in range(18):
                    propose(fraction)
                    try:
                        candidate, _, _ = self.evaluate(active)
                        after = self.objective_components(candidate, active)
                        small = 2e-13 + base.abs()*1e-6
                        if (torch.isfinite(after).all() and after.sum() < base.sum()
                                and (not common or (after <= base+small).all())):
                            committed = True
                            body_norm_sq = sum(delta.double().square().sum().item() for _, _, delta in backbone)
                            change_sq = combined_head.square().sum().item() + body_norm_sq/controls["relax"]**2
                            return fraction, fraction*math.sqrt(change_sq)
                    except FloatingPointError:
                        pass
                    self.last_joint_reductions += 1
                    fraction *= .5
                raise StepNotAccepted("双窗联合阻尼步回溯后仍未满足实际滚动损失的下降条件")
            finally:
                if not committed:
                    propose(0.)


def _write_window_plots(folder, csv_file, windows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    groups = {}
    with csv_file.open(encoding="utf-8", newline="") as handle:
        for r in csv.DictReader(handle):
            groups.setdefault((int(r["start"]), int(r["step"])), []).append(r)
    for start, stop in windows:
        target = folder / f"window_{start}-{stop}" / "loss"
        target.mkdir(parents=True, exist_ok=True)
        for index in range(start, stop+1):
            history = groups.get((start, index), [])
            if not history:
                continue
            fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
            for name in ("total_loss", "data_loss", "physics_loss", "boundary_loss", "weighted_J", "training_loss"):
                ax.plot([int(r["update"]) for r in history], [float(r[name]) for r in history], label=name)
            ax.set(title=f"Window {start}-{stop} | step {index}", xlabel="Shared parameter updates", ylabel="Loss")
            ax.set_yscale("symlog", linthresh=1e-12)
            ax.grid(alpha=.22)
            ax.legend(fontsize=8, ncol=3)
            fig.savefig(target / f"loss_step_{index:05d}.png", dpi=135)
            plt.close(fig)


def fit_transferred_pair(model, optimizer, data, frames, seeds, previous_forcings, physics,
                         gate, windows, logger, *, truncate, max_updates, save_check, schedule,
                         updates, pair_index, pair_count, interface, rates, strategy_state=None):
    problem = PairedRollout(model, data, physics, interface, frames, windows, seeds, previous_forcings, truncate)
    model.eval()
    controls = interface.joint_controls
    problem.gate = gate
    expanded = False if strategy_state is None else strategy_state.get("expanded", False)
    expanded_updates = 0 if strategy_state is None else strategy_state.get("expanded_updates", 0)
    previous_joint = None if strategy_state is None else strategy_state.get("previous_joint")
    previous_active_count=None if strategy_state is None else strategy_state.get("previous_active_count")
    previous_worst=None if strategy_state is None else strategy_state.get("previous_worst")
    active = {} if strategy_state is None else dict(strategy_state["active"])
    focus = {} if strategy_state is None else dict(strategy_state.get("focus", []))
    realign = False if strategy_state is None else strategy_state.get("data_momentum_pending", False)
    data_ratio = 1. if strategy_state is None else strategy_state.get("data_ratio", 1.)
    last_data_lr = 0. if strategy_state is None else strategy_state.get("last_data_lr", 0.)
    last_rejections = 0 if strategy_state is None else strategy_state.get("last_rejections", 0)
    readout_updates = 0 if strategy_state is None else strategy_state.get("data_readout_updates", 0)
    passes = 0 if strategy_state is None else strategy_state["passes"]
    first_pass = None if strategy_state is None else strategy_state["first_pass"]
    flags = [p.requires_grad for p in model.parameters()]
    calibrated_sizes=set(() if strategy_state is None else strategy_state.get("calibrated_sizes",()))
    saved_readout=None if strategy_state is None else strategy_state.get("conditional_readout")
    if saved_readout is not None and not getattr(model,"modela_conditional_readout",None):
        from modela_recurrent_calibration import protect_conditional
        model.modela_conditional_readout=saved_readout
        protect_conditional(model,optimizer,saved_readout["size"],saved_readout["modes"])
    attempted_candidates=set(() if strategy_state is None else strategy_state.get("joint_candidate_experiments",()))
    def try_shared_calibration():
        from modela_recurrent_calibration import calibrate_pair
        width=model.blocks[0].ln_mlp1[1].layers[0].out_features
        fresh=((width//2,False,False),(width,True,True),(width,False,True),
               (width,False,False),(width//2,True,False),(width,True,False))
        options=[(width,False,True,True)]+[(w,d,c,False) for w,d,c in fresh]
        for count,changed_drive,adaptive_centers,enrich in options:
            existing=getattr(model,"modela_conditional_readout",None)
            if enrich and (not active or not existing or existing["size"]>=count):
                continue
            key=(f"{count}_preserved_residual" if enrich else
                 f"{count}_{'increment' if changed_drive else 'amplitude'}_{'residual' if adaptive_centers else 'uniform'}")
            if key in attempted_candidates or (not active and count in calibrated_sizes):
                continue
            if existing and tuple(existing.get("candidate_shape",(existing["size"],False,False)))==(count,changed_drive,adaptive_centers):
                continue
            attempted_candidates.add(key)
            calibrated_sizes.add(-count if changed_drive else count)
            def observe(trial_update,stage,rows):
                dest=folder/"candidate_history.csv"
                new_file=not dest.is_file()
                with dest.open("a",newline="",encoding="utf-8") as stream:
                    writer=csv.writer(stream)
                    if new_file:
                        writer.writerow(("from_shared_update","candidate","trial_update","stage","start","step","active",
                                         "max_data_rmse","pde_rmse","boundary_rmse","data_loss","physics_loss","boundary_loss",
                                         "L_J","weighted_J","training_loss","constraint_penalty"))
                    for (start,index),values in rows.items():
                        data_loss=data_objective(values[:4],problem.data_weights.get((start,index))).item()
                        m=values.tolist()
                        enabled=(start,index) in active
                        weighted=interface.coefficient*m[8] if enabled else 0.
                        total=data_loss+(m[4]+m[6] if enabled else 0.)+weighted
                        writer.writerow((updates,key,trial_update,stage,start,index,int(enabled),
                                         math.sqrt(max(m[:4])),m[5],m[7],data_loss,m[4],m[6],m[8],weighted,total,m[9] if enabled else 0.))
            if enrich:
                from modela_window_enrichment import enrich_pair
                result=enrich_pair(problem,optimizer,active,gate,controls,count,observe)
            else:
                result=calibrate_pair(problem,optimizer,active,gate,controls,count,use_drive_change=changed_drive,
                                      adaptive_centers=adaptive_centers,observe=observe)
            if result is not None:
                logger.event("shared_recurrent_calibration",shared_update=updates+1,**result)
                return result
        return None
    folder = logger.folder / f"pair_{pair_index:02d}_{windows[0][0]}-{windows[-1][1]}"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "per_step_history.csv"
    store = csv_path.open("x", encoding="utf-8", newline="")
    cols = ("update","start","stop","step","active","handoff","learning_rate","total_loss","data_loss",
            "physics_loss","boundary_loss","L_J","lambda_J","weighted_J","training_loss","max_data_rmse",
            "configured_adam_lr_for_position","position_head_damping","shared_head_damping",
            "optimized_data_loss","data_focus_at","data_weight_Ax","data_weight_Ay","data_weight_Az","data_weight_phi",
            "last_accepted_data_lr","next_data_lr","last_data_backtracks","shared_data_readout_updates",
            "joint_repair_penalty","shared_expanded_updates","last_profiled_body_lr",
            "pde_rmse","boundary_rmse","parameter_change")
    writer = csv.DictWriter(store, fieldnames=cols)
    writer.writeheader()
    change = 0.
    try:
        while True:
            rows, traces, _ = problem.evaluate(active)
            snapshots = {k: v.tolist() for k, v in rows.items()}
            for key, v in snapshots.items():
                if key not in active and max(v[:4]) <= interface.activate_rmse**2:
                    active[key] = updates
                elif key not in active and key not in focus and data_gate_split(rows[key][:4], interface.activate_rmse):
                    focus[key] = updates
                    realign = True
            problem.data_weights = {key: gate_channel_weights(rows[key][:4], interface.activate_rmse)
                                    for key in focus if key not in active}
            joint = bool(active)
            rate = rates[int(joint)]
            for group in optimizer.param_groups:
                group["lr"] = rate
            base = problem.objective_components(rows, active)
            all_ok = (len(active) == len(rows) and all(max(v[:4]) <= gate.data_rmse**2 and
                      v[5] <= gate.physics_tolerance and v[7] <= gate.boundary_tolerance
                      for v in snapshots.values()))
            if joint and getattr(interface,"joint_feasibility_at_handoff",False):
                expanded = True
            before_passes, before_first = passes, first_pass
            passes = passes+1 if all_ok else 0
            if passes >= 2 and first_pass is None:
                first_pass = updates
            accepted = passes >= 2
            if (len(active)==len(rows) and not all_ok and previous_joint is not None and
                    previous_joint-base.sum().item() <= torch.finfo(data.coordinates.dtype).eps*base.sum().item()):
                expanded = True
            same_handoff=previous_active_count==len(active)
            worst_ratio=max(max(max(v[:4])**.5/gate.data_rmse,v[5]/gate.physics_tolerance,
                                v[7]/gate.boundary_tolerance) for v in snapshots.values())
            grows_in_both=all(max(snapshots[a,b][:4])>max(max(snapshots[a,a][:4]),interface.activate_rmse**2)
                              for a,b in windows)
            if getattr(model,"modela_conditional_readout",None) and joint and not all_ok:
                unresolved_joint=len(active)==len(rows) and previous_worst is not None and worst_ratio>=previous_worst
                unresolved_cold=len(active)<len(rows) and same_handoff and grows_in_both
                if unresolved_joint or unresolved_cold:
                    expanded=True
            previous_active_count,previous_worst=len(active),worst_ratio
            repair_mean = sum(v[9] for k,v in snapshots.items() if expanded and k in active)/len(rows)
            for start, stop in windows:
                for index in range(start, stop+1):
                    key = (start, index)
                    m = snapshots[key]
                    data_loss = sum(m[:4])/4
                    enabled = key in active
                    j_weight = interface.coefficient if enabled else 0.
                    penalty = m[9] if expanded and enabled else 0.
                    shares = problem.data_weights.get(key)
                    fitted_data = data_objective(rows[key][:4], shares).item()
                    shares = [.25]*4 if shares is None else shares.tolist()
                    writer.writerow(dict(update=updates, start=start, stop=stop, step=index, active=int(enabled),
                        handoff=active.get(key, -1), learning_rate=rates[int(enabled)], total_loss=data_loss+m[4]+m[6],
                        configured_adam_lr_for_position=0. if enabled else rates[0],
                        position_head_damping=controls["damping"] if enabled else 0.,
                        shared_head_damping=controls["damping"] if joint else 0.,
                        last_accepted_data_lr=last_data_lr, next_data_lr=0. if enabled else data_ratio*rates[0],
                        last_data_backtracks=last_rejections, shared_data_readout_updates=readout_updates,
                        joint_repair_penalty=penalty, shared_expanded_updates=expanded_updates,
                        last_profiled_body_lr=problem.last_profiled_body_lr,
                        data_loss=data_loss, optimized_data_loss=fitted_data, data_focus_at=focus.get(key, -1),
                        data_weight_Ax=shares[0], data_weight_Ay=shares[1], data_weight_Az=shares[2], data_weight_phi=shares[3],
                        physics_loss=m[4], boundary_loss=m[6],
                        L_J=m[8], lambda_J=j_weight, weighted_J=j_weight*m[8],
                        training_loss=fitted_data+float(enabled)*(m[4]+m[6])+j_weight*m[8]+penalty,
                        max_data_rmse=math.sqrt(max(m[:4])), pde_rmse=m[5], boundary_rmse=m[7],
                        parameter_change=change))
            store.flush()
            vector = torch.stack(tuple(rows.values()))
            mean, worst = vector.mean(0).tolist(), vector.amax(0).tolist()
            status = "accepted" if accepted else "limit_reached" if updates >= max_updates else "training"
            record = StepProgress(windows[-1][1], updates, status, sum(mean[:4])/4+mean[4]+mean[6],
                sum(mean[:4])/4, tuple(math.sqrt(x) for x in worst[:4]), mean[4], worst[5], mean[6], worst[7],
                **field_metrics(traces[windows[-1]][windows[-1][1]], frames[windows[-1][1]].target),
                components={"interface_vector_relative_mse": mean[8], "weighted_interface_vector": base[3].item(),
                            "optimized_objective": base.sum().item()+repair_mean, "optimized_data_loss": base[0].item(),
                            "joint_repair_penalty": repair_mean, "expanded_updates": expanded_updates,
                            "data_learning_rate": rates[0], "boundary_learning_rate": rates[1],
                            "applied_adam_lr": (last_data_lr or rates[0]) if len(active)<len(rows) else 0.,
                            "damping": controls["damping"] if joint else 0., "active_window_positions": len(active)},
                stage=("joint" if len(active)==len(rows) else "mixed" if joint else "data"), physics_weight=float(joint), boundary_weight=float(joint))
            logger.progress(record)
            def strategy_snapshot():
                return dict(active=list(active.items()), focus=list(focus.items()), data_momentum_pending=realign,
                            passes=before_passes, first_pass=before_first, data_ratio=data_ratio,
                            last_data_lr=last_data_lr, last_rejections=last_rejections, data_readout_updates=readout_updates,
                            expanded=expanded, expanded_updates=expanded_updates, previous_joint=previous_joint,
                            calibrated_sizes=sorted(calibrated_sizes),joint_candidate_experiments=sorted(attempted_candidates),
                            previous_active_count=previous_active_count,
                            previous_worst=previous_worst,
                            conditional_readout=getattr(model,"modela_conditional_readout",None))

            # 两条轨迹共用一个可覆盖的断点，保存的参数与本次真实逐位置评估一致。
            save_check(updates,schedule,traces if accepted else None,strategy_snapshot())
            if accepted:
                return traces, updates
            if updates >= max_updates:
                raise StepNotAccepted(f"双窗完成 {updates} 次共享更新，逐位置验收未全部通过")
            if (len(active)<len(rows) and (readout_updates or expanded or same_handoff) and grows_in_both and
                    not getattr(model,"modela_conditional_readout",None)):
                calibrated=try_shared_calibration()
                if calibrated is not None:
                    change=calibrated["change"]
                    readout_updates+=1
                    data_ratio,realign,expanded=1.,True,False
                    last_data_lr,last_rejections=0.,0
                    updates+=1
                    continue
            if expanded and joint:
                fraction, change, rank = problem.expanded_update(active,gate,controls,optimizer,rates,try_shared_calibration)
                if fraction:
                    optimizer.state.pop(problem.head.weight,None)
                    optimizer.state.pop(problem.head.bias,None)
                    expanded_updates += 1
                    last_data_lr, last_rejections = 0., 0
                    previous_joint = base.sum().item() if len(active)==len(rows) else None
                    logger.event("shared_expanded_readout", shared_update=updates+1, rank=rank, fraction=fraction,
                                 profiled_body_lr=problem.last_profiled_body_lr)
                    updates += 1
                    continue
                expanded = False
            used_readout = False
            precision_limited = data_ratio <= math.sqrt(torch.finfo(data.coordinates.dtype).eps)
            if joint:
                set_linear_precision(model, "head")
                data_updates = (problem.data_adam_proposal(active, optimizer, rates[0]*data_ratio, flags, realign=realign)
                                if len(active) < len(rows) else ())
                for parameter in model.parameters():
                    parameter.requires_grad_(False)
                problem.head.requires_grad_(True)
                common = controls["common"] == "always" or (controls["common"] == "accepted" and first_pass is not None)
                try:
                    if data_updates and precision_limited:
                        data_updates = problem.with_data_readout(active, data_updates)
                        used_readout = True
                    try:
                        fraction, change = problem.damped_update(active, base, traces, controls, common, data_updates)
                    except StepNotAccepted:
                        if not data_updates or used_readout:
                            raise
                        data_updates = problem.with_data_readout(active, data_updates)
                        used_readout = True
                        fraction, change = problem.damped_update(active, base, traces, controls, common, data_updates)
                    if data_updates:
                        applied = data_ratio * fraction/controls["relax"]
                        last_data_lr = rates[0] * applied
                        data_ratio = min(1., 2.*applied)
                    else:
                        last_data_lr = 0.
                    last_rejections = problem.last_joint_reductions if data_updates else 0
                    for parameter, _, _, moments in data_updates:
                        if moments is None:
                            optimizer.state.pop(parameter, None)
                        else:
                            optimizer.state[parameter] = moments
                except StepNotAccepted:
                    fraction, change, rank = problem.expanded_update(active,gate,controls,optimizer,rates,try_shared_calibration)
                    if not fraction:
                        recovered=try_shared_calibration()
                        if recovered is None:
                            save_check(updates, schedule, None, strategy_snapshot())
                            raise
                        fraction,change,rank=1.,recovered["change"],recovered["size"]*(len(model.blocks)-1)
                    expanded = True
                    expanded_updates += 1
                    used_readout = False
                    last_data_lr, last_rejections = 0., 0
                    optimizer.state.pop(problem.head.weight,None)
                    optimizer.state.pop(problem.head.bias,None)
                    logger.event("shared_expanded_readout", shared_update=updates+1, rank=rank, fraction=fraction,
                                 profiled_body_lr=problem.last_profiled_body_lr)
                except Exception:
                    save_check(updates, schedule, None, strategy_snapshot())
                    raise
            else:
                optimizer.zero_grad(set_to_none=True)
                problem.evaluate(active, backward=True)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                if not active:
                    def trial_loss():
                        measured, _, _ = problem.evaluate(active)
                        return problem.objective_components(measured, active).sum().item()
                    def fit_data_head():
                        from modela_data_readout import try_data_readout
                        direction = problem.cold_readout(active)
                        return try_data_readout(problem.data_readout_layer(),direction,base.sum().item(),trial_loss)
                    head_fraction = fit_data_head() if precision_limited or not readout_updates else 0.
                    if not head_fraction:
                        try:
                            fraction, data_ratio, last_rejections, _ = guarded_adam_step(
                                optimizer, trial_loss, base.sum().item(), data_ratio, realign=realign)
                            last_data_lr = rates[0]*fraction
                        except StepNotAccepted:
                            head_fraction = 0. if precision_limited else fit_data_head()
                            if not head_fraction:
                                recovered=try_shared_calibration()
                                if recovered is None:
                                    save_check(updates, schedule, None, strategy_snapshot())
                                    raise
                                head_fraction=1.
                                change=recovered["change"]
                    if head_fraction:
                        used_readout = True
                        layer=problem.data_readout_layer()
                        optimizer.state.pop(layer.weight,None)
                        optimizer.state.pop(layer.bias,None)
                        last_data_lr, last_rejections = 0., 0
                else:
                    optimizer.step()
                    last_data_lr, last_rejections = rates[0], 0
            previous_joint = base.sum().item() if len(active)==len(rows) else None
            realign = used_readout
            if used_readout:
                readout_updates += 1
                data_ratio = 1.
            updates += 1
    finally:
        for parameter, flag in zip(model.parameters(), flags, strict=True):
            parameter.requires_grad_(flag)
        store.close()
        _write_window_plots(folder, csv_path, windows)

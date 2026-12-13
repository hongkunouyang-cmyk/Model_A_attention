"""在原末层截断空间不能验收时，用稳定的奇异值分解在共享输出层内继续联合优化。"""
from dataclasses import dataclass, replace
import math

import torch


@dataclass
class FieldRecord:
    index: int
    context: object
    target: torch.Tensor
    field: torch.Tensor
    previous_slot: int | None = None
    joint: bool = True
    data_weights: torch.Tensor | None = None


def component_limits(physics, gate, terms):
    pde = set(physics.charge_group_names) | set(physics.control_group_names)
    return {key: (gate.physics_tolerance if key in pde else gate.boundary_tolerance)**2
            for key in terms.components}


def violation_penalty(mse, terms, physics, gate):
    penalty = torch.relu(mse-gate.data_rmse**2).sum()
    for key, limit in component_limits(physics, gate, terms).items():
        penalty = penalty + torch.relu(terms.components[key]-limit)
    return penalty


@torch.no_grad()
def spectral_basis(features):
    features = [v.reshape(-1,v.shape[-1]).double() for v in features]
    matrices = [torch.cat((v,torch.ones_like(v[:,:1])),dim=1) for v in features]
    return spectral_matrices(matrices)


@torch.no_grad()
def spectral_matrices(matrices, device=None):
    count = sum(len(v) for v in matrices)
    device = matrices[0].device if device is None else device
    if len(matrices) == 1:
        left, singular, right = torch.linalg.svd(matrices[0].to(device), full_matrices=False, driver="gesvd")
    else:
        triangular = None
        for matrix in matrices:
            local = torch.linalg.qr(matrix.to(device),mode="r").R
            triangular = local if triangular is None else torch.linalg.qr(torch.cat((triangular,local)),mode="r").R
        _,singular,right = torch.linalg.svd(triangular,full_matrices=False,driver="gesvd")
    keep = singular > singular[0]*max(count, matrices[0].shape[1])*torch.finfo(torch.float64).eps
    transform = right[keep].T * (math.sqrt(count)/singular[keep])
    if len(matrices)==1:
        basis=[left[:,keep]*math.sqrt(count)]
    else:
        # 多窗口的全部位置使用同一组坐标。大基底按位置存回主存，保持双精度。
        destination=device
        if matrices[0].device.type=="cpu" and torch.device(device).type=="cuda":
            available,_=torch.cuda.mem_get_info(device)
            width=transform.shape[1]
            needed=8*width*(count+len(matrices)*width+2*max(map(len,matrices)))
            if needed>available*.75:
                destination="cpu"
        basis=[(v.to(device)@transform).to(destination) for v in matrices]
    return basis, transform


class WindowDataRegion:
    """两条自由滚动轨迹中，各位置在同一组末层参数上的四个数据误差约束。"""
    def __init__(self, problem):
        rhs,constant=[],[]
        width=problem.transform.shape[1]
        self.gram=problem.transform.new_empty((len(problem.rows),width,width))
        for i,(row,stored) in enumerate(zip(problem.rows,problem.basis,strict=True)):
            basis=stored.to(problem.transform.device)
            gap=(row.target.double()-row.field.double())[0]/problem.scale.double()
            n=len(basis)
            torch.mm(basis.T,basis,out=self.gram[i])
            self.gram[i].div_(n)
            rhs.append(gap.T@basis/n)
            constant.append(gap.square().mean(0))
        self.rhs,self.constant=torch.stack(rhs),torch.stack(constant)
        margin=128*torch.finfo(problem.rows[0].field.dtype).eps
        self.limit=problem.gate.data_rmse**2*(1.-margin)
        self.slack=problem.gate.data_rmse**2*margin*.25
        self.channels=torch.arange(len(problem.scale),device=self.gram.device)

    def values(self,z):
        product=torch.matmul(self.gram,z.T).transpose(1,2)
        return self.constant+((product-2.*self.rhs)*z[None]).sum(2),product-self.rhs

    def project(self,z):
        trial=z.clone()
        for _ in range(min(96,self.gram.shape[-1])):
            values,half_gradient=self.values(trial)
            bad,rows=(values-self.limit).max(0)
            if bad.max().item()<=self.slack:
                break
            direction=half_gradient[rows,self.channels]
            square=direction.square().sum(1)
            if ((square==0)&(bad>self.slack)).any().item():
                break
            step=bad.clamp_min(0)/(2.*square.clamp_min(torch.finfo(z.dtype).tiny))
            trial=trial-step[:,None]*direction
        return trial


class SharedHeadCorrection:
    def __init__(self, records, physics, interface, scale, gate, basis):
        self.rows, self.physics, self.interface = records, physics, interface
        self.scale, self.gate = scale, gate
        self.basis, self.transform = basis
        self.active_sets = []
        with torch.no_grad():
            for row in records:
                mse, terms, _ = self.parts(row, row.field, row.context.previous, False)
                names = [] if not row.joint else [k for k,lim in component_limits(physics,gate,terms).items()
                                                  if terms.components[k].item()>lim]
                bad = (mse > gate.data_rmse**2) if row.joint else torch.zeros_like(mse, dtype=torch.bool)
                self.active_sets.append((bad, names))

    def parts(self, row, field, previous, homogeneous):
        shares = row.data_weights
        error = field/self.scale if homogeneous else (field-row.target)/self.scale
        mse = error.square().mean(dim=(0,1))
        loss = mse.mean() if shares is None else (mse * shares.to(mse)).sum()
        if not row.joint:
            return mse, None, loss
        ctx = replace(row.context, previous=previous,
                      forcing=torch.zeros_like(row.context.forcing) if homogeneous else row.context.forcing)
        term = self.physics(field, ctx)
        interface = self.interface
        if homogeneous:
            j = interface.predicted_current(field, previous)[interface.fit_mask]
            j_loss = (j * interface.edge_root_weight[:,None]).square().mean() / interface.reference_energy(row.index)
        else:
            j_loss = interface.window_loss(row.index, field, previous)
        return mse, term, loss + term.loss + term.boundary_loss + interface.coefficient*j_loss

    @torch.no_grad()
    def assess(self, fields):
        losses, passed, excesses = [], True, []
        for row, current in zip(self.rows, fields, strict=True):
            previous = row.context.previous if row.previous_slot is None else fields[row.previous_slot]
            mse, term, value = self.parts(row,current,previous,False)
            if row.joint:
                penalty = violation_penalty(mse,term,self.physics,self.gate)
                value = value + penalty
                excesses.append(penalty)
                passed = passed and penalty.item() == 0.
            else:
                passed = False
            losses.append(value)
        excess = torch.stack(excesses).sum().item() if excesses else 0.
        return torch.stack(losses).mean().item(),passed,excess

    def merit(self,fields):
        loss,passed,_ = self.assess(fields)
        return loss,passed

    def gradient(self, q, homogeneous):
        result = torch.zeros_like(q)
        with torch.enable_grad():
            for i,row in enumerate(self.rows):
                z = q.detach().requires_grad_(True)
                def delta(slot):
                    return ((self.basis[slot].to(z.device)@z.T).unsqueeze(0)*self.scale.double()).to(row.field)
                current = delta(i)
                previous = (torch.zeros_like(row.context.previous) if row.previous_slot is None
                            else delta(row.previous_slot))
                if not homogeneous:
                    current, previous = row.field+current, row.context.previous+previous
                mse, term, loss = self.parts(row,current,previous,homogeneous)
                bad, names = self.active_sets[i]
                loss = loss + mse[bad].sum()
                if term is not None:
                    for key in names:
                        loss = loss + term.components[key]
                result.add_(torch.autograd.grad(loss,z)[0].detach()/len(self.rows))
        return result

    @torch.no_grad()
    def feasible_step(self, head, rollout, controls, baseline=None):
        """固定特征下先满足逐分量数据约束，再沿可行方向降低原始联合目标。"""
        if not all(r.joint for r in self.rows):
            return 0., 0.
        row = self.rows[0]
        zero=self.transform.new_zeros((len(self.scale),self.transform.shape[1]))
        region=None
        if len(self.rows)==1:
            a=self.basis[0]
            gap=(row.target.double()-row.field.double())[0]/self.scale.double()
            center=gap.T@a/len(a)
            floor=(gap-a@center.T).square().mean(0)
            squared_limit=self.gate.data_rmse**2
            if floor.max().item() >= squared_limit:
                return 0.,0.
            margin=64*torch.finfo(row.field.dtype).eps
            radius=((squared_limit-floor)*(1.-margin)-margin*floor).clamp_min(0).sqrt()
            def project(z):
                delta=z-center
                ratio=radius/delta.norm(dim=1).clamp_min(torch.finfo(z.dtype).tiny)
                return center+delta*ratio.clamp(max=1.)[:,None]
        else:
            region=WindowDataRegion(self)
            project=region.project

        base_fields = [r.field for r in self.rows]
        current_merit,previously_passed,previous_excess = self.assess(base_fields)
        baseline = current_merit if baseline is None else baseline
        z = project(zero)
        if region is not None and region.values(z)[0].max().item()>region.limit+region.slack:
            return 0.,0.
        saved_active = self.active_sets
        self.active_sets = [(torch.zeros_like(bad),names) for bad,names in saved_active]
        try:
            g0 = self.gradient(zero,False)
            lr = 1.
            for _ in range(min(64,z.numel())):
                g = g0+self.gradient(z,True)+controls["damping"]*z
                d = project(z-lr*g)-z
                gain = -(g*d).sum().item()
                if not math.isfinite(gain) or gain <= torch.finfo(row.field.dtype).eps*max(baseline,1e-30):
                    break
                hd = self.gradient(d,True)+controls["damping"]*d
                curvature = (d*hd).sum().item()
                if not math.isfinite(curvature) or curvature <= 0:
                    break
                z.add_(d,alpha=controls["relax"]*min(1.,gain/curvature))
                lr = d.square().sum().item()/curvature
        finally:
            self.active_sets = saved_active
        direction = z@self.transform.T
        if direction.norm().item() == 0:
            return 0., 0.
        original = head.weight.clone(), head.bias.clone()
        committed = False
        try:
            head.weight.add_(direction[:,:-1])
            head.bias.add_(direction[:,-1])
            value,passed,excess = self.assess(rollout())
            precision=torch.finfo(row.field.dtype).eps
            approaching=(not previously_passed and excess < (1.-precision)*previous_excess
                         and baseline-value > precision*baseline)
            if (passed or approaching) and math.isfinite(value) and value < baseline:
                committed = True
                return controls["relax"], direction.norm().item()
            return 0., 0.
        finally:
            if not committed:
                head.weight.copy_(original[0])
                head.bias.copy_(original[1])

    def direction(self, damping):
        z = self.transform.new_zeros((len(self.scale),self.transform.shape[1]))
        residual = -self.gradient(z,False)
        d = residual.clone()
        energy = residual.square().sum()
        initial = energy.sqrt().item()
        if not math.isfinite(initial) or not initial:
            return None
        for _ in range(min(256,z.numel())):
            hp = self.gradient(d,True) + damping*d
            curvature = (d*hp).sum().item()
            if not math.isfinite(curvature) or curvature <= 0.:
                break
            step = energy.item()/curvature
            z.add_(d,alpha=step)
            residual.add_(hp,alpha=-step)
            new = residual.square().sum()
            if new.sqrt().item() <= initial*1e-4:
                break
            d = residual + (new/energy)*d
            energy = new
        return z@self.transform.T

    @torch.no_grad()
    def update(self, head, rollout, controls):
        origin = head.weight.clone(),head.bias.clone()
        baseline, already_passed = self.merit([row.field for row in self.rows])
        direction = self.direction(controls["damping"])
        if direction is None:
            return 0.,0.
        fraction, accepted = controls["relax"], False
        try:
            while fraction >= torch.finfo(torch.float64).eps:
                head.weight.copy_(origin[0]+fraction*direction[:,:-1])
                head.bias.copy_(origin[1]+fraction*direction[:,-1])
                try:
                    value, passed = self.merit(rollout())
                except FloatingPointError:
                    value, passed = math.inf,False
                resolved = baseline-value > torch.finfo(self.rows[0].field.dtype).eps*baseline
                maintained = already_passed and passed and value < baseline
                if (resolved or maintained) and (not already_passed or passed):
                    accepted = True
                    return fraction, fraction*direction.norm().item()
                if torch.equal(head.weight,origin[0]) and torch.equal(head.bias,origin[1]):
                    break
                fraction *= .5
            return 0.,0.
        finally:
            if not accepted:
                head.weight.copy_(origin[0])
                head.bias.copy_(origin[1])

@torch.no_grad()
def correct_single_head(model, predict, ctx, target, scale, physics, gate, interface, *, check_reachability=True):
    head = model.blocks[-1].ln_mlp2[-1]
    captured = []
    hook = None if interface.expanded_basis is not None else head.register_forward_pre_hook(
        lambda _, args: captured.append(args[0].detach()))
    try:
        _, field = predict()
    finally:
        if hook is not None:
            hook.remove()
    if interface.expanded_basis is None:
        interface.expanded_basis = spectral_basis(captured)
    record = FieldRecord(ctx.index,ctx,target,field)
    a = interface.expanded_basis[0][0]
    error = (target.double()-field.double())[0]/scale.double()
    free_residual = error-a@(a.T@error/len(a))
    interface.full_feature_data_floor = free_residual.square().mean(0).sqrt().tolist()
    if check_reachability and max(interface.full_feature_data_floor) > gate.data_rmse:
        return 0.,0.
    problem = SharedHeadCorrection([record],physics,interface,scale,gate,interface.expanded_basis)
    rollout = lambda: [predict()[1]]
    fraction, change = problem.feasible_step(head,rollout,interface.joint_controls)
    if not fraction:
        fraction, change = problem.update(head,rollout,interface.joint_controls)
    interface.expanded_head_rank = problem.transform.shape[1]
    return fraction, change

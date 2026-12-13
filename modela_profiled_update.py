"""真实联合损失停滞时，调整原网络主干并在同一候选内重新拟合其末层。"""
import math

import torch

from modela_constrained_readout import SharedHeadCorrection, spectral_basis, violation_penalty


@torch.no_grad()
def capture_basis(head, make_records):
    saved = []
    hook = head.register_forward_pre_hook(lambda _,inputs: saved.append(inputs[0].detach()))
    try:
        rows = make_records()
    finally:
        hook.remove()
    return rows, spectral_basis(saved)


@torch.no_grad()
def profile_residual(rows, basis, scale, reference=None):
    coordinates, transform = basis
    count = sum(len(h) for h in coordinates)
    gaps = [((row.target if reference is None else reference[i]).double()-row.field.double())[0]/scale.double()
            for i,row in enumerate(rows)]
    coeff = sum(gap.T@h for gap,h in zip(gaps,coordinates,strict=True))/count
    floors = torch.stack([(gap-h@coeff.T).square().mean(0) for gap,h in zip(gaps,coordinates,strict=True)])
    return coeff@transform.T,floors


def profile_score(floors, tolerance):
    return (torch.relu(floors-tolerance**2).sum().item(),floors.max().item(),floors.mean().item())


def profiled_body_step(model, optimizer, make_records, body_gradient, physics, interface, scale, gate, controls, rates):
    """检查每个候选的真实联合损失。只有主干和末层一起通过验证，才写入共享优化器动量。"""
    head = model.blocks[-1].ln_mlp2[-1]
    model.eval()
    original_head = head.weight.detach().clone(),head.bias.detach().clone()
    flags = [p.requires_grad for p in model.parameters()]
    baseline_rows, basis = capture_basis(head,make_records)
    base_problem = SharedHeadCorrection(baseline_rows,physics,interface,scale,gate,basis)
    old_fields = [row.field for row in baseline_rows]
    baseline, passed_before = base_problem.merit(old_fields)
    adjustment, base_floors = profile_residual(baseline_rows,basis,scale)
    training_mask = base_floors > gate.data_rmse**2
    moves, accepted = [], False
    try:
        with torch.no_grad():
            head.weight.copy_(original_head[0]+adjustment[:,:-1])
            head.bias.copy_(original_head[1]+adjustment[:,-1])
        for p in model.parameters():
            p.requires_grad_(True)
        head.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            body_gradient(training_mask)
        groups, refs = [], []
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                clones = [p.detach().clone().requires_grad_(True) for p in params]
                groups.append(dict({k:v for k,v in group.items() if k!="params"},params=clones,lr=1.))
                refs.extend(zip(params,clones,strict=True))
        if not refs:
            return None
        fresh = torch.optim.Adam(groups)
        for p,q in refs:
            q.grad = p.grad.detach()
        fresh.step()
        with torch.no_grad():
            for p,q in refs:
                moves.append((p,p.detach().clone(),q.detach()-p.detach(),fresh.state[q]))
            body_norm = sum(origin.double().square().sum().item() for _,origin,_,_ in moves)
            delta_norm = sum(d.double().square().sum().item() for _,_,d,_ in moves)
            if not math.isfinite(delta_norm) or delta_norm <= 0.:
                return None
            radius = math.sqrt(body_norm/delta_norm)
            def propose(rate):
                for p,origin,d,_ in moves:
                    p.copy_(origin).add_(d,alpha=rate)
                head.weight.copy_(original_head[0])
                head.bias.copy_(original_head[1])
            tested = {}
            def probe(rate):
                if rate in tested:
                    return tested[rate]
                propose(rate)
                try:
                    trial_rows, trial_basis = capture_basis(head,make_records)
                    _,floors = profile_residual(trial_rows,trial_basis,scale)
                    result = profile_score(floors,gate.data_rmse)
                except FloatingPointError:
                    result = (math.inf,math.inf,math.inf)
                tested[rate] = result
                return result
            small, rate = min(rates[1],radius),min(rates[0],radius)
            if not rate>0.:
                return None
            probe(small)
            best = probe(rate)
            while rate < radius:
                rate = min(2.*rate,radius)
                score = probe(rate)
                if score >= best:
                    break
                best = score
            if tested[small] < tested[min(rates[0],radius)]:
                rate,previous = small,tested[small]
                while rate > torch.finfo(torch.float32).eps*small:
                    rate *= .5
                    score = probe(rate)
                    if score >= previous:
                        break
                    previous = score
            for rate in sorted(tested,key=tested.get):
                if not math.isfinite(tested[rate][0]):
                    continue
                propose(rate)
                trial_rows, trial_basis = capture_basis(head,make_records)
                transport, _ = profile_residual(trial_rows,trial_basis,scale,old_fields)
                head.weight.copy_(original_head[0]+transport[:,:-1])
                head.bias.copy_(original_head[1]+transport[:,-1])
                try:
                    rows, fresh_basis = capture_basis(head,make_records)
                    correction = SharedHeadCorrection(rows,physics,interface,scale,gate,fresh_basis)
                    def rollout():
                        return [r.field for r in make_records()]
                    fraction,_ = correction.update(head,rollout,controls)
                    after,passed = correction.merit(rollout())
                except FloatingPointError:
                    continue
                if not fraction or not after<baseline or (passed_before and not passed):
                    continue
                for p,_,_,state in moves:
                    optimizer.state[p] = state
                optimizer.state.pop(head.weight,None)
                optimizer.state.pop(head.bias,None)
                head_change = ((head.weight-original_head[0]).square().sum()
                               +(head.bias-original_head[1]).square().sum()).item()
                accepted = True
                return dict(lr=rate,fraction=fraction,rank=correction.transform.shape[1],
                            change=math.sqrt(rate*rate*delta_norm+head_change),merit=after)
        return None
    finally:
        if not accepted:
            with torch.no_grad():
                for p,origin,_,_ in moves:
                    p.copy_(origin)
                head.weight.copy_(original_head[0])
                head.bias.copy_(original_head[1])
        for p,flag in zip(model.parameters(),flags,strict=True):
            p.requires_grad_(flag)
        model.zero_grad(set_to_none=True)

@torch.no_grad()
def balance_history(model, optimizer, make_records, physics, interface, scale, gate, controls):
    """用先前模型预测的实际幅度调节已有历史输入权重，按完整联合损失验算。"""
    if getattr(model,"modela_geometry_hooks",None):
        return None
    layer, head = model.preprocess.layers[0], model.blocks[-1].ln_mlp2[-1]
    stats = []
    def collect(_, args):
        x = args[0].detach().reshape(-1,args[0].shape[-1]).double()
        stats.append((x.sum(0),x.square().sum(0),len(x)))
    hook = layer.register_forward_pre_hook(collect)
    try:
        rows, basis = capture_basis(head,make_records)
    finally:
        hook.remove()
    if not rows or not all(row.joint for row in rows):
        return None
    count = sum(n for _,_,n in stats)
    mean = sum(s for s,_,_ in stats)/count
    variance = (sum(s for _,s,_ in stats)/count-mean.square()).clamp_min(0.)
    wi, bi = layer.weight.detach().clone(), layer.bias.detach().clone()
    hw, hb = head.weight.detach().clone(), head.bias.detach().clone()
    strength = variance.sqrt()*wi.double().square().mean(0).sqrt()
    history = strength[3:7]
    gains = torch.where(history>0, strength[:3].median()/history, torch.ones_like(history)).clamp_min(1.)
    if gains.max().item() <= 1.+torch.finfo(wi.dtype).eps:
        return None
    previous_fields = [r.field for r in rows]
    base_problem = SharedHeadCorrection(rows,physics,interface,scale,gate,basis)
    baseline, passed_before = base_problem.merit(previous_fields)
    committed = False
    try:
        for power in (1., .5):
            layer.weight[:,3:7].copy_(wi[:,3:7].double()*gains.pow(power))
            layer.bias.copy_(bi.double()+((wi.double()-layer.weight.double())*mean).sum(1))
            head.weight.copy_(hw)
            head.bias.copy_(hb)
            try:
                trial_rows, trial_basis = capture_basis(head,make_records)
                transport, _ = profile_residual(trial_rows,trial_basis,scale,previous_fields)
                head.weight.add_(transport[:,:-1])
                head.bias.add_(transport[:,-1])
                rows, trial_basis = capture_basis(head,make_records)
                problem = SharedHeadCorrection(rows,physics,interface,scale,gate,trial_basis)
                def rollout():
                    return [r.field for r in make_records()]
                fraction, change = problem.feasible_step(head,rollout,controls,baseline)
                if not fraction:
                    fraction, change = problem.update(head,rollout,controls)
                value, passed = problem.merit(rollout())
            except FloatingPointError:
                continue
            if fraction and value < baseline and (not passed_before or passed):
                for parameter in (layer.weight,layer.bias,head.weight,head.bias):
                    optimizer.state.pop(parameter,None)
                committed = True
                return dict(lr=0.,fraction=fraction,rank=problem.transform.shape[1],
                            change=math.sqrt((head.weight-hw).square().sum().item()
                                  +(head.bias-hb).square().sum().item()+(layer.weight-wi).square().sum().item()
                                  +(layer.bias-bi).square().sum().item()),merit=value)
        return None
    finally:
        if not committed:
            layer.weight.copy_(wi)
            layer.bias.copy_(bi)
            head.weight.copy_(hw)
            head.bias.copy_(hb)


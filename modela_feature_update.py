"""当固定输出层的可达误差不足时，用完整联合损失调整已有主干特征。"""
import torch

from modela_data_readout import single_direction
from modela_train import guarded_adam_step


def update_features(model, optimizer, frame, objective, predict, target, scale, data_tolerance, rate):
    head = model.blocks[-1].ln_mlp2[-1]
    flags = [p.requires_grad for p in head.parameters()]
    head.requires_grad_(False)
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    try:
        with torch.enable_grad():
            loss = objective()
            baseline = loss.detach().item()
            loss.backward()
        fraction, next_fraction, rejections, _ = guarded_adam_step(
            optimizer, lambda: objective().item(), baseline, frame.feature_trial_fraction,
            realign=frame.feature_realign)
    finally:
        for p, flag in zip(head.parameters(), flags, strict=True):
            p.requires_grad_(flag)
        optimizer.zero_grad(set_to_none=True)
    frame.feature_trial_fraction = next_fraction
    frame.feature_last_lr = rate * fraction
    frame.feature_backtracks = rejections
    frame.feature_steps += 1
    frame.feature_realign = False
    _, floor = single_direction(model, predict, target, scale, torch.ones_like(scale)/len(scale))
    frame.fixed_feature_data_floor = floor
    if frame.feature_mode == "joint_stationary" or max(floor) <= data_tolerance:
        frame.feature_mode = ""
        frame.feature_realign = True
        frame.feature_trial_fraction = 1.

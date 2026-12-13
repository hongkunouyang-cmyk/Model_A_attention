"""用原有场、PDE、软边界及界面损失在 GPU 上精修 Transolver 的线性输出层。"""
from dataclasses import replace

import torch


class FEMReadoutRefinement:
    def __init__(self, interface, model, predict, target, scale, physics, ctx, origin=None):
        head = model.blocks[-1].ln_mlp2[-1]
        current = (head.weight.detach().clone(), head.bias.detach().clone())
        self.origin = current if origin is None else tuple(t.to(head.weight) for t in origin)
        with torch.no_grad():
            head.weight.copy_(self.origin[0])
            head.bias.copy_(self.origin[1])
        try:
            self.head, base, transform, u, self.data_h, self.data_rhs = interface.readout_system(
                model, predict, target, scale, cutoff=5e-7, ridge=1e-14)
        finally:
            with torch.no_grad():
                head.weight.copy_(current[0])
                head.bias.copy_(current[1])
        self.transform = transform
        self.last_weights = None
        k = u.shape[1]
        width = 4*k
        self.pde_h = torch.empty_like(self.data_h)
        self.bc_h = torch.empty_like(self.data_h)

        # 原弱式及软边界的残差均为线性。对零初态、零激励的各基方向调用同一个物理类，
        # 它的二次损失的梯度正好给出 Hessian 的列，涵盖空气静态消元与全部边界组。
        def gradients(coeff, *, homogeneous):
            batch = coeff.shape[0]
            delta = (torch.einsum("nk,bck->bnc", u, coeff) * scale).to(base.dtype)
            if homogeneous:
                field = delta
                step = replace(ctx, previous=torch.zeros_like(field), forcing=torch.zeros_like(field[..., :1]))
            else:
                field = base + delta
                step = ctx
            result = physics(field, step)
            gp = torch.autograd.grad(result.loss*batch, coeff, retain_graph=True)[0]
            gb = torch.autograd.grad(result.boundary_loss*batch, coeff)[0]
            return gp.reshape(batch, width).detach(), gb.reshape(batch, width).detach()

        with torch.enable_grad():
            zero = u.new_zeros((1,4,k),requires_grad=True)
            gp, gb = gradients(zero, homogeneous=False)
            self.pde_rhs, self.bc_rhs = -2*gp[0], -2*gb[0]
            for first in range(0,width,16):
                indices = torch.arange(first,min(first+16,width),device=u.device)
                directions = u.new_zeros((len(indices),width))
                directions[torch.arange(len(indices),device=u.device),indices] = 1.
                q = directions.reshape(-1,4,k).requires_grad_()
                hp, hb = gradients(q,homogeneous=True)
                self.pde_h[first:first+len(indices)] = hp
                self.bc_h[first:first+len(indices)] = hb
        # 数据项的正规方程等于其 Hessian 的两倍，PDE 与边界用同一系数。
        self.pde_h = self.pde_h + self.pde_h.T
        self.bc_h = self.bc_h + self.bc_h.T
        self.origin_full = torch.cat((self.origin[0].double(),self.origin[1].double()[:,None]),dim=1)
        if not all(torch.isfinite(x).all() for x in
                   (self.pde_h,self.bc_h,self.pde_rhs,self.bc_rhs,self.data_h,self.data_rhs)):
            raise FloatingPointError("末层精修的正规方程含非有限值")

    @torch.no_grad()
    def update(self, weights, fraction=.2):
        """向该轮真实权重下的最小二乘解移动；实际网络前向用于下一轮验收。"""
        if self.last_weights != weights:
            pde, bc = weights
            h = self.data_h + pde*self.pde_h + bc*self.bc_h
            rhs = self.data_rhs + pde*self.pde_rhs + bc*self.bc_rhs
            coeff = torch.linalg.solve(h,rhs).reshape(4,-1)
            self.solution = self.origin_full + coeff @ self.transform.T
            if not torch.isfinite(self.solution).all():
                raise FloatingPointError("末层精修结果含非有限值")
            self.last_weights = weights
        self.head.weight.lerp_(self.solution[:,:-1].to(self.head.weight),fraction)
        self.head.bias.lerp_(self.solution[:,-1].to(self.head.bias),fraction)

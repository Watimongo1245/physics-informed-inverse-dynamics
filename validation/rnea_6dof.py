import math
import numpy as np
import torch
import torch.nn as nn


def skew(v: torch.Tensor) -> torch.Tensor:
    """Convert 3D vectors (..., 3) into skew-symmetric matrices (..., 3, 3)."""
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack([
        torch.stack([zero, -vz, vy], dim=-1),
        torch.stack([vz, zero, -vx], dim=-1),
        torch.stack([-vy, vx, zero], dim=-1),
    ], dim=-2)


def spatial_cross_motion(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    """Spatial velocity cross product v1 x v2 for 6D twists [omega; v_lin]."""
    w1, u1 = v1[..., :3], v1[..., 3:]
    w2, u2 = v2[..., :3], v2[..., 3:]
    return torch.cat([
        torch.cross(w1, w2, dim=-1),
        torch.cross(w1, u2, dim=-1) + torch.cross(u1, w2, dim=-1),
    ], dim=-1)


def spatial_cross_force(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Spatial dual force cross product v x* f for 6D wrenches [moment; force]."""
    w, u = v[..., :3], v[..., 3:]
    n, fn = f[..., :3], f[..., 3:]
    return torch.cat([
        torch.cross(w, n, dim=-1) + torch.cross(u, fn, dim=-1),
        torch.cross(w, fn, dim=-1),
    ], dim=-1)


class DifferentiableRNEA6DOF(nn.Module):
    """
    Vectorized, Autograd-differentiable 6-DOF Spatial RNEA in PyTorch.
    Supports both fixed nominal parameters and learnable masses/friction
    for Differentiable System Identification (Diff-SysID).
    """

    def __init__(
        self,
        masses=None,
        viscous_friction=None,
        coulomb_friction=None,
        learnable_params: bool = False,
        gravity=(0.0, 0.0, -9.81),
        dtype=torch.float64,
    ):
        super().__init__()
        self.dtype = dtype

        # Standard UR5-like 6R Modified DH parameters
        a = [0.0, 0.0, -0.425, -0.39225, 0.0, 0.0]
        alpha = [0.0, math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2]
        d = [0.089159, 0.0, 0.0, 0.10915, 0.09465, 0.0823]
        theta_off = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        default_masses = [3.7, 8.393, 2.275, 1.219, 1.219, 0.1879]
        coms = [
            [0.0, -0.02561, 0.00193],
            [0.2125, 0.0, 0.11336],
            [0.11993, 0.0, 0.0265],
            [0.0, -0.0018, 0.01634],
            [0.0, 0.0018, 0.01634],
            [0.0, 0.0, -0.001159],
        ]
        # Unit-mass normalized COM inertia tensors (scaled dynamically by link mass m_i)
        base_inertias = [
            np.diag([0.010267, 0.010267, 0.00666]) / 3.7,
            np.diag([0.22689, 0.22689, 0.015107]) / 8.393,
            np.diag([0.049443, 0.049443, 0.004095]) / 2.275,
            np.diag([0.11117, 0.11117, 0.21942]) / 1.219,
            np.diag([0.11117, 0.11117, 0.21942]) / 1.219,
            np.diag([0.017136, 0.017136, 0.033822]) / 0.1879,
        ]

        self.register_buffer("a", torch.tensor(a, dtype=dtype))
        self.register_buffer("alpha", torch.tensor(alpha, dtype=dtype))
        self.register_buffer("d", torch.tensor(d, dtype=dtype))
        self.register_buffer("theta_offset", torch.tensor(theta_off, dtype=dtype))
        self.register_buffer("gravity", torch.tensor(gravity, dtype=dtype))
        self.register_buffer("coms", torch.tensor(coms, dtype=dtype))
        self.register_buffer("unit_inertias", torch.tensor(np.array(base_inertias), dtype=dtype))

        m_init = torch.tensor(default_masses if masses is None else masses, dtype=dtype)
        bv_init = torch.zeros(6, dtype=dtype) if viscous_friction is None else torch.tensor(viscous_friction, dtype=dtype)
        fc_init = torch.zeros(6, dtype=dtype) if coulomb_friction is None else torch.tensor(coulomb_friction, dtype=dtype)

        if learnable_params:
            # Optimize log_masses so physical masses remain strictly positive
            self.log_masses = nn.Parameter(torch.log(m_init))
            self.viscous_friction = nn.Parameter(bv_init.clone())
            self.coulomb_friction = nn.Parameter(fc_init.clone())
        else:
            self.register_buffer("log_masses", torch.log(m_init))
            self.register_buffer("viscous_friction", bv_init)
            self.register_buffer("coulomb_friction", fc_init)

    @property
    def masses(self) -> torch.Tensor:
        return torch.exp(self.log_masses)

    def _build_spatial_inertias(self) -> torch.Tensor:
        """Assemble (6, 6, 6) spatial inertia tensors differentiably w.r.t. link masses."""
        m = self.masses
        eye3 = torch.eye(3, dtype=self.dtype, device=m.device)
        I_list = []
        for i in range(6):
            mi = m[i]
            ci = self.coms[i]
            Ic = mi * self.unit_inertias[i]
            cx = skew(ci)
            Io = Ic - mi * (cx @ cx)
            top = torch.cat([Io, mi * cx], dim=-1)
            bot = torch.cat([-mi * cx, mi * eye3], dim=-1)
            I_list.append(torch.cat([top, bot], dim=-2))
        return torch.stack(I_list, dim=0)

    def _joint_transforms(self, q: torch.Tensor) -> torch.Tensor:
        """Compute spatial motion transforms ^i X_{i-1} of shape (B, 6, 6, 6)."""
        B = q.shape[0]
        theta = q + self.theta_offset.unsqueeze(0)
        ct, st = torch.cos(theta), torch.sin(theta)
        ca = torch.cos(self.alpha).unsqueeze(0).expand(B, 6)
        sa = torch.sin(self.alpha).unsqueeze(0).expand(B, 6)
        zeros = torch.zeros_like(ct)

        R_prev_curr = torch.stack([
            torch.stack([ct, -st, zeros], dim=-1),
            torch.stack([st * ca, ct * ca, -sa], dim=-1),
            torch.stack([st * sa, ct * sa, ca], dim=-1),
        ], dim=-2)
        R = R_prev_curr.transpose(-1, -2)

        a_b = self.a.unsqueeze(0).expand(B, 6)
        d_b = self.d.unsqueeze(0).expand(B, 6)
        p = torch.stack([a_b, -d_b * sa, d_b * ca], dim=-1)
        px = skew(p)
        neg_R_px = -torch.matmul(R, px)
        Z3 = torch.zeros_like(R)

        top = torch.cat([R, Z3], dim=-1)
        bot = torch.cat([neg_R_px, R], dim=-1)
        return torch.cat([top, bot], dim=-2)

    def inverse_dynamics(
        self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, include_friction: bool = True
    ) -> torch.Tensor:
        """Batched RNEA: (B, 6), (B, 6), (B, 6) -> tau (B, 6)."""
        B = q.shape[0]
        X_up = self._joint_transforms(q)
        I_spatial = self._build_spatial_inertias()

        v_prev = q.new_zeros((B, 6))
        a_prev = q.new_zeros((B, 6))
        a_prev[:, 3:] = -self.gravity.unsqueeze(0).expand(B, 3)

        f_list = []
        for i in range(6):
            Xi = X_up[:, i]
            vJ = q.new_zeros((B, 6))
            vJ[:, 2] = qd[:, i]

            vi = torch.einsum("bij,bj->bi", Xi, v_prev) + vJ
            ai = torch.einsum("bij,bj->bi", Xi, a_prev) + spatial_cross_motion(vi, vJ)
            ai = ai.clone()
            ai[:, 2] = ai[:, 2] + qdd[:, i]

            Ii = I_spatial[i]
            fi = (ai @ Ii) + spatial_cross_force(vi, vi @ Ii)

            f_list.append(fi)
            v_prev = vi
            a_prev = ai

        taus = [None] * 6
        f_curr = f_list[5]
        for i in range(5, -1, -1):
            taus[i] = f_curr[:, 2]
            if i > 0:
                Xi = X_up[:, i]
                f_curr = f_list[i - 1] + torch.einsum("bji,bj->bi", Xi, f_curr)

        tau = torch.stack(taus, dim=-1)
        if include_friction:
            tau = (
                tau
                + qd * self.viscous_friction.unsqueeze(0)
                + torch.tanh(qd / 0.05) * self.coulomb_friction.unsqueeze(0)
            )
        return tau

    def forward(self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor) -> torch.Tensor:
        return self.inverse_dynamics(q, qd, qdd, include_friction=True)

    @torch.no_grad()
    def mass_matrix_and_bias(self, q: torch.Tensor, qd: torch.Tensor):
        """Extract exact M(q) (B, 6, 6) and bias h(q, qd) = C*qd + g + tau_fric (B, 6)."""
        zeros = torch.zeros_like(q)
        h = self.inverse_dynamics(q, qd, zeros, include_friction=True)

        orig_g = self.gravity.clone()
        self.gravity.zero_()
        M_cols = []
        for j in range(6):
            ej = torch.zeros_like(q)
            ej[:, j] = 1.0
            M_cols.append(self.inverse_dynamics(q, zeros, ej, include_friction=False))
        self.gravity.copy_(orig_g)
        M = torch.stack(M_cols, dim=-1)
        return M, h

    @torch.no_grad()
    def forward_dynamics(self, q: torch.Tensor, qd: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Compute joint accelerations qdd = M(q)^{-1} (tau - h(q, qd))."""
        M, h = self.mass_matrix_and_bias(q, qd)
        return torch.linalg.solve(M, (tau - h).unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def rk4_step(self, q: torch.Tensor, qd: torch.Tensor, tau: torch.Tensor, dt: float = 0.001):
        """4th-order Runge-Kutta integration step (dt = 1 ms)."""
        k1_q = qd
        k1_qd = self.forward_dynamics(q, qd, tau)

        k2_q = qd + 0.5 * dt * k1_qd
        k2_qd = self.forward_dynamics(q + 0.5 * dt * k1_q, k2_q, tau)

        k3_q = qd + 0.5 * dt * k2_qd
        k3_qd = self.forward_dynamics(q + 0.5 * dt * k2_q, k3_q, tau)

        k4_q = qd + dt * k3_qd
        k4_qd = self.forward_dynamics(q + dt * k3_q, k4_q, tau)

        q_next = q + (dt / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
        qd_next = qd + (dt / 6.0) * (k1_qd + 2 * k2_qd + 2 * k3_qd + k4_qd)
        return q_next, qd_next

    @torch.no_grad()
    def total_energy(self, q: torch.Tensor, qd: torch.Tensor) -> torch.Tensor:
        """Total mechanical energy (KE + PE) for Phase-1 RK4 conservation validation."""
        B = q.shape[0]
        X_up = self._joint_transforms(q)
        I_spatial = self._build_spatial_inertias()

        v_prev = q.new_zeros((B, 6))
        KE = q.new_zeros((B,))
        for i in range(6):
            Xi = X_up[:, i]
            vJ = q.new_zeros((B, 6))
            vJ[:, 2] = qd[:, i]
            vi = torch.einsum("bij,bj->bi", Xi, v_prev) + vJ
            KE = KE + 0.5 * torch.sum(vi * (vi @ I_spatial[i]), dim=-1)
            v_prev = vi

        T = torch.eye(4, dtype=self.dtype, device=q.device).unsqueeze(0).expand(B, 4, 4).clone()
        theta = q + self.theta_offset.unsqueeze(0)
        ct, st = torch.cos(theta), torch.sin(theta)
        ca = torch.cos(self.alpha).unsqueeze(0).expand(B, 6)
        sa = torch.sin(self.alpha).unsqueeze(0).expand(B, 6)
        a_b = self.a.unsqueeze(0).expand(B, 6)
        d_b = self.d.unsqueeze(0).expand(B, 6)
        zeros, ones = torch.zeros_like(ct), torch.ones_like(ct)

        PE = q.new_zeros((B,))
        m = self.masses
        for i in range(6):
            Ti = torch.stack([
                torch.stack([ct[:, i], -st[:, i], zeros[:, i], a_b[:, i]], dim=-1),
                torch.stack([st[:, i] * ca[:, i], ct[:, i] * ca[:, i], -sa[:, i], -d_b[:, i] * sa[:, i]], dim=-1),
                torch.stack([st[:, i] * sa[:, i], ct[:, i] * sa[:, i], ca[:, i], d_b[:, i] * ca[:, i]], dim=-1),
                torch.stack([zeros[:, i], zeros[:, i], zeros[:, i], ones[:, i]], dim=-1),
            ], dim=-2)
            T = torch.bmm(T, Ti)
            com_h = torch.cat([self.coms[i], torch.ones(1, dtype=self.dtype, device=q.device)]).unsqueeze(0).expand(B, 4)
            p_world = torch.bmm(T, com_h.unsqueeze(-1)).squeeze(-1)[:, :3]
            PE = PE - m[i] * torch.sum(p_world * self.gravity.unsqueeze(0), dim=-1)
        return KE + PE


def run_phase1_validation():
    """Verify M(q) symmetry/SPD properties and 1.0s RK4 energy conservation at dt=1ms."""
    plant = DifferentiableRNEA6DOF(dtype=torch.float64)
    q_chk = torch.randn(16, 6, dtype=torch.float64)
    qd_chk = torch.randn(16, 6, dtype=torch.float64)
    M, _ = plant.mass_matrix_and_bias(q_chk, qd_chk)

    sym_err = (M - M.transpose(-1, -2)).abs().max().item()
    min_eig = torch.linalg.eigvalsh(M).min().item()

    q0 = torch.tensor([[0.3, -0.8, 0.6, -0.4, 0.5, -0.2]], dtype=torch.float64)
    qd0 = torch.tensor([[0.4, -0.3, 0.5, -0.2, 0.3, 0.1]], dtype=torch.float64)
    zero_tau = torch.zeros_like(q0)
    E0 = plant.total_energy(q0, qd0).item()
    q_c, qd_c = q0.clone(), qd0.clone()
    for _ in range(1000):
        q_c, qd_c = plant.rk4_step(q_c, qd_c, zero_tau, dt=0.001)
    E1 = plant.total_energy(q_c, qd_c).item()

    print(f"[Phase-1 Validation] M(q) Symmetry Max Err : {sym_err:.3e}")
    print(f"[Phase-1 Validation] M(q) Min Eigenvalue   : {min_eig:.6f} (>0 SPD)")
    print(f"[Phase-1 Validation] 1.0s RK4 Energy Drift : {abs(E1 - E0) / abs(E0):.3e}")


if __name__ == "__main__":
    run_phase1_validation()
"""Latent vector fields and the neural-ODE integrator with zero-order-hold actions."""
import torch
import torch.nn as nn
from torchdiffeq import odeint, odeint_adjoint


def mlp(in_dim, out_dim, hidden=256, n_layers=3, zero_init_last=True):
    layers, d = [], in_dim
    for _ in range(n_layers):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    last = nn.Linear(d, out_dim)
    if zero_init_last:  # f ~ 0 at init -> identity dynamics, stable start
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class MLPDynamics(nn.Module):
    """dz/dt = f([z, u])."""

    def __init__(self, latent_dim, action_dim=0, hidden=256, n_layers=3, zero_init_last=True):
        super().__init__()
        self.action_dim = action_dim
        self.net = mlp(latent_dim + action_dim, latent_dim, hidden, n_layers, zero_init_last)

    def forward(self, z, u=None):
        inp = z if (u is None or self.action_dim == 0) else torch.cat([z, u], -1)
        return self.net(inp)


class SecondOrderDynamics(nn.Module):
    """Mechanical prior: z = [q, v]; dq/dt = v, dv/dt = g([q, v, u])."""

    def __init__(self, latent_dim, action_dim=0, hidden=256, n_layers=3, zero_init_last=True):
        super().__init__()
        if latent_dim % 2 != 0:
            raise ValueError("second_order dynamics need an even latent_dim")
        self.action_dim = action_dim
        self.half = latent_dim // 2
        self.net = mlp(latent_dim + action_dim, self.half, hidden, n_layers, zero_init_last)

    def forward(self, z, u=None):
        v = z[..., self.half:]
        inp = z if (u is None or self.action_dim == 0) else torch.cat([z, u], -1)
        return torch.cat([v, self.net(inp)], -1)


def build_dynamics(cfg, latent_dim, action_dim):
    kind = cfg.get("type", "mlp")
    kw = dict(hidden=int(cfg.get("hidden", 256)), n_layers=int(cfg.get("n_layers", 3)),
              zero_init_last=bool(cfg.get("zero_init_last", True)))
    if kind == "mlp":
        return MLPDynamics(latent_dim, action_dim, **kw)
    if kind == "second_order":
        return SecondOrderDynamics(latent_dim, action_dim, **kw)
    raise ValueError(f"unknown dynamics type '{kind}'")


# ----------------------------------------------------------------------------- fixed-step steppers
# Native implementations (no torchdiffeq overhead) used for fixed-step solvers without adjoint.

def _euler(f, z, h):
    return z + h * f(z)


def _midpoint(f, z, h):
    return z + h * f(z + 0.5 * h * f(z))


def _rk4(f, z, h):
    k1 = f(z)
    k2 = f(z + 0.5 * h * k1)
    k3 = f(z + 0.5 * h * k2)
    k4 = f(z + h * k3)
    return z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


_STEPPERS = {"euler": _euler, "midpoint": _midpoint, "rk4": _rk4}


class _Controlled(nn.Module):
    """Adapts f(z, u) to torchdiffeq's f(t, z) with u held constant over one segment."""

    def __init__(self, func):
        super().__init__()
        self.func = func
        self.u = None

    def forward(self, t, z):
        return self.func(z, self.u)


class LatentODE(nn.Module):
    """Integrates z over frame intervals; actions are zero-order-held per interval.

    Each interval is solved separately so a piecewise-constant input is handled exactly.
    Fixed-step solvers (euler/midpoint/rk4) take ``n_substeps`` steps per interval and run
    natively; adaptive solvers (e.g. dopri5) and ``adjoint=True`` go through torchdiffeq.
    """

    FIXED_STEP = set(_STEPPERS)

    def __init__(self, func, dt, solver="rk4", n_substeps=4, adjoint=False, rtol=1e-4, atol=1e-5,
                 time_unit="physical"):
        super().__init__()
        self.cfunc = _Controlled(func)
        self.step_dt = float(dt) if time_unit == "physical" else 1.0
        self.solver, self.n_substeps, self.adjoint = solver, int(n_substeps), bool(adjoint)
        self.rtol, self.atol = float(rtol), float(atol)
        if solver not in self.FIXED_STEP and solver not in ("dopri5", "dopri8", "bosh3", "adaptive_heun", "fehlberg2"):
            raise ValueError(f"unknown solver '{solver}'")

    @property
    def func(self):
        return self.cfunc.func

    def _step_native(self, z, u):
        stepper = _STEPPERS[self.solver]
        h = self.step_dt / self.n_substeps
        f = lambda x: self.func(x, u)  # noqa: E731
        for _ in range(self.n_substeps):
            z = stepper(f, z, h)
        return z

    def _step_torchdiffeq(self, z, u):
        solve = odeint_adjoint if self.adjoint else odeint
        t = torch.tensor([0.0, self.step_dt], device=z.device, dtype=z.dtype)
        if self.solver in self.FIXED_STEP:
            kwargs = dict(method=self.solver, options={"step_size": self.step_dt / self.n_substeps})
        else:
            kwargs = dict(method=self.solver, rtol=self.rtol, atol=self.atol)
        self.cfunc.u = u
        out = solve(self.cfunc, z, t, **kwargs)[-1]
        self.cfunc.u = None
        return out

    def integrate(self, z0, actions=None, n_steps=None):
        """z0 (B, d), actions (B, H, A) or None -> latents (B, H+1, d) at frame times."""
        if n_steps is None:
            if actions is None:
                raise ValueError("n_steps required when actions is None")
            n_steps = actions.shape[1]
        native = self.solver in self.FIXED_STEP and not self.adjoint
        step = self._step_native if native else self._step_torchdiffeq
        zs, z = [z0], z0
        for h in range(n_steps):
            z = step(z, None if actions is None else actions[:, h])
            zs.append(z)
        return torch.stack(zs, 1)

    def vector_field(self, z, u=None):
        return self.func(z, u)

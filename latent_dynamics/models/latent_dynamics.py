"""Encoder + latent neural ODE + decoder."""
import torch
import torch.nn as nn

from .autoencoder import Decoder, Encoder
from .ode import LatentODE, build_dynamics


class LatentDynamicsModel(nn.Module):
    """x_{t-K+1..t} --encode--> z_t --ODE(u)--> z_{t+1..t+H} --decode--> x_hat_{t..t+H}.

    The encoder sees K stacked frames so the latent can contain velocity information;
    the decoder renders a single frame from a single latent.
    """

    def __init__(self, cfg, action_dim, dt, image_size):
        super().__init__()
        self.K = int(cfg.context_len)
        self.latent_dim = int(cfg.latent_dim)
        self.image_size = int(image_size)
        self.dt = float(dt)
        self.use_actions = bool(cfg.get("use_actions", True)) and action_dim > 0
        self.action_dim = int(action_dim) if self.use_actions else 0

        self.encoder = Encoder(3 * self.K, self.latent_dim, image_size, **dict(cfg.get("encoder", {})))
        self.decoder = Decoder(self.latent_dim, 3, image_size, **dict(cfg.get("decoder", {})))
        ode_cfg = dict(cfg.ode)
        func = build_dynamics(ode_cfg, self.latent_dim, self.action_dim)
        self.ode = LatentODE(
            func, dt=dt, solver=ode_cfg.get("solver", "rk4"), n_substeps=ode_cfg.get("n_substeps", 4),
            adjoint=ode_cfg.get("adjoint", False), rtol=ode_cfg.get("rtol", 1e-4),
            atol=ode_cfg.get("atol", 1e-5), time_unit=ode_cfg.get("time_unit", "physical"))

    # ------------------------------------------------------------------ encode / decode
    def encode(self, frames_ctx):
        """(B, K, 3, H, W) -> (B, d)."""
        B, K, C, H, W = frames_ctx.shape
        if K != self.K:
            raise ValueError(f"expected {self.K} context frames, got {K}")
        return self.encoder(frames_ctx.reshape(B, K * C, H, W))

    def encode_sequence(self, frames):
        """(B, T, 3, H, W) -> (B, T-K+1, d): latent for every window of K consecutive frames.

        Output index i corresponds to frame time K-1+i.
        """
        B, T, C, H, W = frames.shape
        K = self.K
        win = frames.unfold(1, K, 1)                             # (B, T-K+1, C, H, W, K)
        win = win.permute(0, 1, 5, 2, 3, 4).reshape(B * (T - K + 1), K * C, H, W)
        return self.encoder(win).view(B, T - K + 1, self.latent_dim)

    def decode(self, z):
        """(..., d) -> (..., 3, H, W)."""
        lead = z.shape[:-1]
        x = self.decoder(z.reshape(-1, self.latent_dim))
        return x.view(*lead, 3, self.image_size, self.image_size)

    # ------------------------------------------------------------------ dynamics
    def rollout(self, frames_ctx, actions=None, horizon=None):
        """Encode K context frames and integrate `horizon` steps. Returns (B, horizon+1, d)."""
        z0 = self.encode(frames_ctx)
        act = actions[:, :horizon] if (self.use_actions and actions is not None) else None
        return self.ode.integrate(z0, act, horizon)

    def predict_frames(self, frames_ctx, actions=None, horizon=None):
        return self.decode(self.rollout(frames_ctx, actions, horizon))

    def num_parameters(self):
        return {name: sum(p.numel() for p in m.parameters())
                for name, m in [("encoder", self.encoder), ("decoder", self.decoder), ("ode", self.ode)]}

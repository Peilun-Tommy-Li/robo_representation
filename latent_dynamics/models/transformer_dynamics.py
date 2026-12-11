"""CNN encoder + causal Transformer over (latent, action) tokens + CNN decoder.

    frame_t --encoder--> z_t                                   (one latent per single RGB frame)
    [(z_{t-W+1}, a_{t-W+1}), ..., (z_t, a_t)] --Transformer--> z_{t+1}
    z_{t+1} --decoder--> predicted frame_{t+1}

``a_t`` is the action applied between frame t and frame t+1. In a rollout the first W latents come
from the encoder (observed context); every later latent is the Transformer's own prediction, fed
back as the next token together with the recorded action. The Transformer always sees the W most
recent tokens, so rollouts of any length run exactly as in training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .autoencoder import Decoder, Encoder


class Block(nn.Module):
    """Pre-norm Transformer block with causal self-attention."""

    def __init__(self, d_model, n_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.dropout = n_heads, float(dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
                                 nn.Linear(mlp_ratio * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class CausalTransformer(nn.Module):
    """(latents (B, T, d), actions (B, T, A)) -> next-latent prediction at every position (B, T, d)."""

    def __init__(self, latent_dim, action_dim, window, d_model=256, n_layers=4, n_heads=4, mlp_ratio=4,
                 dropout=0.0, residual=True):
        super().__init__()
        self.window, self.residual = int(window), bool(residual)
        self.z_in = nn.Linear(latent_dim, d_model)
        self.a_in = nn.Linear(action_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(self.window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers))
        self.ln = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, latent_dim)
        if self.residual:  # start as the identity map z_{t+1} = z_t
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

    def forward(self, z, a):
        T = z.shape[1]
        if T > self.window:
            raise ValueError(f"sequence length {T} exceeds the Transformer window {self.window}")
        x = self.z_in(z) + self.a_in(a) + self.pos[-T:]
        for blk in self.blocks:
            x = blk(x)
        y = self.out(self.ln(x))
        return z + y if self.residual else y


class TransformerDynamicsModel(nn.Module):
    def __init__(self, cfg, action_dim, image_size):
        super().__init__()
        self.K = int(cfg.context_len)
        self.latent_dim = int(cfg.latent_dim)
        self.image_size = int(image_size)
        self.action_dim = int(action_dim)
        self.encoder = Encoder(3, self.latent_dim, image_size, **dict(cfg.get("encoder", {})))
        self.decoder = Decoder(self.latent_dim, 3, image_size, **dict(cfg.get("decoder", {})))
        self.transformer = CausalTransformer(self.latent_dim, self.action_dim, window=self.K,
                                             residual=cfg.get("residual", True),
                                             **dict(cfg.get("transformer", {})))

    def encode(self, frames):
        """(B, T, 3, H, W) -> (B, T, d); every frame is encoded on its own."""
        B, T = frames.shape[:2]
        return self.encoder(frames.flatten(0, 1)).view(B, T, self.latent_dim)

    def decode(self, z):
        """(..., d) -> (..., 3, H, W)."""
        lead = z.shape[:-1]
        return self.decoder(z.reshape(-1, self.latent_dim)).view(*lead, 3, self.image_size, self.image_size)

    def rollout(self, frames_ctx, actions, horizon):
        """Autoregressive latent rollout.

        frames_ctx: (B, K, 3, H, W) observed frames 0..K-1.
        actions:    (B, >= K-1+horizon, A); actions[:, i] is applied between frame i and frame i+1.
        Returns predicted latents for frames K..K+horizon-1, shape (B, horizon, d).
        """
        if frames_ctx.shape[1] != self.K:
            raise ValueError(f"expected {self.K} context frames, got {frames_ctx.shape[1]}")
        return self.rollout_latents(self.encode(frames_ctx), actions, horizon)

    def rollout_latents(self, z_ctx, actions, horizon):
        """Same as ``rollout`` but starting from the K context latents (B, K, d). Used by planners."""
        K = self.K
        if actions.shape[1] < K - 1 + horizon:
            raise ValueError(f"need {K - 1 + horizon} actions, got {actions.shape[1]}")
        zs = list(z_ctx.unbind(1))                               # latents of frames 0..K-1
        for h in range(horizon):
            z_win = torch.stack(zs[-K:], 1)                      # frames h..h+K-1 (predictions once h > 0)
            a_win = actions[:, h:h + K]
            zs.append(self.transformer(z_win, a_win)[:, -1])     # latent of frame K+h
        return torch.stack(zs[K:], 1)

    def predict_frames(self, frames_ctx, actions, horizon):
        return self.decode(self.rollout(frames_ctx, actions, horizon))

    def num_parameters(self):
        return {name: sum(p.numel() for p in m.parameters())
                for name, m in [("encoder", self.encoder), ("transformer", self.transformer),
                                ("decoder", self.decoder)]}

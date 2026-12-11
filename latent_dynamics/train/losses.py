"""Multi-horizon reconstruction objective."""
import torch


def horizon_weights(n, scheme="uniform", gamma=0.95, device=None):
    if scheme == "uniform":
        return torch.ones(n, device=device)
    if scheme == "geometric":
        return gamma ** torch.arange(n, device=device, dtype=torch.float32)
    raise ValueError(f"unknown horizon weighting '{scheme}'")


def compute_losses(model, batch, horizon, cfg):
    """Losses for one batch of windows of length K + horizon.

    recon  : sum_h w_h || D(z_h) - x_h ||^2 with z_h from integrating the ODE from z_0 (h = 0..H)
    ae     : || D(E(x_h)) - x_h ||^2 for every frame in the window (plain autoencoding)
    latent : || z_h - E(x_h) ||^2, integrated latent vs. encoder latent at the same time
    z_reg  : mean ||E(x)||^2 (optional, keeps the latent scale bounded)
    The weighted sum is multiplied by ``cfg.loss_scale`` ("pixels" = C*H*W, default).

    Returns (total, logs, aux). ``logs`` are detached scalars; ``aux`` holds tensors for plotting.
    """
    K, H = model.K, int(horizon)
    frames = batch["frames"]
    if frames.shape[1] != K + H:
        raise ValueError(f"window length {frames.shape[1]} != K + H = {K + H}")

    lw = cfg.loss_weights
    z_enc = model.encode_sequence(frames)                      # (B, H+1, d) for times K-1 .. K+H-1
    x_true = frames[:, K - 1:]                                 # (B, H+1, 3, h, w)
    use_ode = lw.get("recon", 1.0) > 0 or lw.get("latent", 0.0) > 0
    if use_ode:
        z0 = z_enc[:, 0]
        act = batch["actions"][:, K - 1:K - 1 + H] if model.use_actions else None
        z_pred = model.ode.integrate(z0, act, H)               # (B, H+1, d)
        x_pred = model.decode(z_pred)
    else:                                                      # AE warm-up: no dynamics
        z_pred = z_enc.detach()
        x_pred = x_true
    mse_h = ((x_pred - x_true) ** 2).mean(dim=(0, 2, 3, 4))    # (H+1,)
    w = horizon_weights(H + 1, cfg.get("horizon_weighting", "uniform"), cfg.get("gamma", 0.95), mse_h.device)
    recon = (w * mse_h).sum() / w.sum()

    total = lw.get("recon", 1.0) * recon
    logs = {"recon": recon, "mse_h0": mse_h[0], "mse_h1": mse_h[min(1, H)], "mse_hH": mse_h[-1]}

    if lw.get("ae", 0.0) > 0:
        ae = ((model.decode(z_enc) - x_true) ** 2).mean()
        total = total + lw.ae * ae
        logs["ae"] = ae
    if lw.get("latent", 0.0) > 0 and H > 0:
        target = z_enc[:, 1:].detach() if cfg.get("detach_latent_target", False) else z_enc[:, 1:]
        lat = ((z_pred[:, 1:] - target) ** 2).mean()
        total = total + lw.latent * lat
        logs["latent"] = lat
    if lw.get("z_reg", 0.0) > 0:
        zr = (z_enc ** 2).mean()
        total = total + lw.z_reg * zr
        logs["z_reg"] = zr
    # Scale the whole objective so gradients are O(1) for Adam. "pixels" multiplies by C*H*W, i.e.
    # a per-image *sum* of squared errors; the per-pixel mean (scale 1) gives ~1e-4 gradient norms on
    # scenes with a small foreground, below Adam's epsilon, and training stalls on the mean image.
    scale = cfg.get("loss_scale", "pixels")
    scale = float(x_true[0, 0].numel()) if scale == "pixels" else float(scale)
    total = scale * total
    logs["total"] = total
    logs = {k: v.detach() for k, v in logs.items()}
    aux = {"x_pred": x_pred, "x_true": x_true, "z_pred": z_pred, "z_enc": z_enc, "mse_h": mse_h.detach()}
    return total, logs, aux

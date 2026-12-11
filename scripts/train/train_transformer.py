#!/usr/bin/env python3
"""Train the CNN encoder + causal Transformer + CNN decoder on video-action data.

    python3 scripts/train/train_transformer.py --config configs/prr_arm_transformer.yaml --run_dir runs/prr_arm_tf_v0

Objective (the only loss): encode K observed frames, roll the Transformer forward H steps on its own
predicted latents and the recorded actions, decode, and average the pixel MSE over the H future frames.
Gradients flow through the whole rollout into all three components.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

from latent_dynamics.data.dataset import TrajectoryDataset, state_features  # noqa: E402
from latent_dynamics.eval.probes import RidgeProbe, r2_score  # noqa: E402
from latent_dynamics.eval.visualize import plot_horizon_curves, rollout_gif  # noqa: E402
from latent_dynamics.models.transformer_dynamics import TransformerDynamicsModel  # noqa: E402
from latent_dynamics.train.trainer import ScalarLogger  # noqa: E402
from latent_dynamics.utils.config import get_device, load_config, make_run_dir, save_config, seed_everything  # noqa: E402


def rollout_loss(model, batch, H):
    """L = 1/H sum_h MSE(I_hat_{t+h}, I_{t+h}); future frames are used as targets only."""
    K = model.K
    frames = batch["frames"]                                     # (B, K+H, 3, h, w)
    pred = model.predict_frames(frames[:, :K], batch["actions"], H)
    return F.mse_loss(pred, frames[:, K:K + H]), pred


@torch.no_grad()
def long_rollout(model, ds, traj_idx, horizon, chunk=32):
    """Open-loop rollout from the first K frames of validation episodes.

    Returns x_pred / x_true (B, horizon, 3, h, w), z_pred (B, horizon, d), states (B, horizon, S).
    """
    K, outs = model.K, []
    traj_idx = list(traj_idx)
    for i in range(0, len(traj_idx), chunk):
        b = ds.get_windows(traj_idx[i:i + chunk], 0, K + horizon)
        z = model.rollout(b["frames"][:, :K], b["actions"], horizon)
        outs.append({"x_pred": model.decode(z), "x_true": b["frames"][:, K:], "x_last": b["frames"][:, K - 1],
                     "z_pred": z, "states": b["states"][:, K:]})
    return {k: torch.cat([o[k] for o in outs], 0) for k in outs[0]}


@torch.no_grad()
def encoder_probe(model, train_ds, val_ds, alpha, n_fit=200, chunk=32):
    """Ridge probe: per-frame encoder latent -> simulator state features. Fit on train, test on val."""
    def collect(ds, idx):
        zs, ss = [], []
        for i in range(0, len(idx), chunk):
            b = ds.get_windows(idx[i:i + chunk])
            zs.append(model.encode(b["frames"]))
            ss.append(b["states"])
        y, names = state_features(torch.cat(ss, 0), ds.meta)
        return torch.cat(zs, 0), y, names
    z_fit, y_fit, names = collect(train_ds, list(range(min(n_fit, train_ds.n_traj))))
    z_te, y_te, _ = collect(val_ds, list(range(val_ds.n_traj)))
    probe = RidgeProbe(alpha).fit(z_fit.flatten(0, 1), y_fit.flatten(0, 1))
    r2 = r2_score(y_te.flatten(0, 1), probe.predict(z_te.flatten(0, 1)))
    return probe, names, {n: float(v) for n, v in zip(names, r2)}


@torch.no_grad()
def evaluate(model, cfg, train_ds, val_ds, run_dir, step, logger, final=False):
    model.eval()
    K, H = model.K, int(cfg.train.horizon)
    gen = torch.Generator().manual_seed(int(cfg.seed) + 12345)
    val = sum(rollout_loss(model, val_ds.sample_windows(int(cfg.train.batch_size), K + H, gen), H)[0].item()
              for _ in range(8)) / 8

    eval_h = min(int(cfg.eval.horizon), val_ds.traj_len - K)
    res = long_rollout(model, val_ds, range(min(int(cfg.eval.n_traj), val_ds.n_traj)), eval_h)
    mse_h = ((res["x_pred"] - res["x_true"]) ** 2).mean(dim=(0, 2, 3, 4)).cpu()            # (eval_h,)
    base_h = ((res["x_last"][:, None] - res["x_true"]) ** 2).mean(dim=(0, 2, 3, 4)).cpu()   # copy last context frame
    scalars = {"val/loss": val, "rollout/mse_mean": mse_h.mean().item(),
               "rollout/baseline_mse_mean": base_h.mean().item(),
               f"rollout/mse_first{H}": mse_h[:H].mean().item(),
               f"rollout/baseline_first{H}": base_h[:H].mean().item()}
    for h in sorted({1, 5, 10, 20, eval_h}):
        if h <= eval_h:
            scalars[f"rollout/mse_h{h}"] = mse_h[h - 1].item()
    logger.log(scalars, step)
    print(f"  [val@{step}] loss(H={H})={val:.3e} | open-loop: first {H} steps {mse_h[:H].mean():.3e} "
          f"(copy-last {base_h[:H].mean():.3e}); {eval_h} steps mean {mse_h.mean():.3e} "
          f"(copy-last {base_h.mean():.3e})", flush=True)

    out = os.path.join(run_dir, "eval")
    plot_horizon_curves({"model": mse_h.numpy(), "copy-last": base_h.numpy()},
                        os.path.join(out, f"step{step:07d}_mse.png"), ylabel="pixel MSE",
                        xlabel="prediction step - 1")
    n_gif = int(cfg.eval.get("n_gif", 3))
    rollout_gif(res["x_true"][:n_gif], res["x_pred"][:n_gif], os.path.join(out, f"step{step:07d}.gif"),
                fps=int(round(1.0 / val_ds.dt)), upscale=3)

    if final:
        probe, names, r2 = encoder_probe(model, train_ds, val_ds, float(cfg.eval.get("probe_alpha", 1e-2)))
        y, _ = state_features(res["states"], val_ds.meta)                         # (B, eval_h, F)
        var = y.flatten(0, 1).double().var(0, unbiased=False)
        r2_h = torch.stack([r2_score(y[:, h], probe.predict(res["z_pred"][:, h]), var) for h in range(eval_h)])
        summary = {"step": step, "val_loss": val, "mse_per_step": mse_h.tolist(),
                   "copy_last_mse_per_step": base_h.tolist(), "probe_names": names,
                   "probe_r2_encoder": r2, "probe_r2_rollout_per_step": r2_h.cpu().tolist()}
        with open(os.path.join(run_dir, "final_eval.json"), "w") as f:
            json.dump(summary, f, indent=1)
        print("  encoder-latent linear probe R^2 (val): " + ", ".join(f"{n}={v:.3f}" for n, v in r2.items()))
        print(f"  probe on predicted latents, mean R^2 at step 1/{H}/{eval_h}: "
              f"{r2_h[0].mean():.3f} / {r2_h[H - 1].mean():.3f} / {r2_h[-1].mean():.3f}")
    model.train()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--override", nargs="*", default=[], help="key.subkey=value ...")
    p.add_argument("--run_dir", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval_only", default=None, help="checkpoint to evaluate (no training)")
    p.add_argument("--init_from", default=None, help="checkpoint whose model weights start a new training run")
    args = p.parse_args()

    cfg = load_config(args.config, args.override)
    seed_everything(int(cfg.seed))
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    data_device = device if cfg.data.get("on_gpu", True) else "cpu"
    train_ds = TrajectoryDataset(os.path.join(cfg.data.dir, "train.npz"), data_device)
    val_ds = TrajectoryDataset(os.path.join(cfg.data.dir, "val.npz"), data_device)
    print(f"train: {train_ds.n_traj} x {train_ds.traj_len} frames, image {train_ds.image_size}, "
          f"action dim {train_ds.action_dim} | val: {val_ds.n_traj} episodes")

    model = TransformerDynamicsModel(cfg.model, train_ds.action_dim, train_ds.image_size).to(device)
    print("parameters:", model.num_parameters())
    run_dir = args.run_dir or make_run_dir(cfg.get("run_root", "runs"), cfg.name)
    os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)
    logger = ScalarLogger(run_dir)

    tc = cfg.train
    K, H, steps, bs = model.K, int(tc.horizon), int(tc.steps), int(tc.batch_size)
    if args.eval_only:
        state = torch.load(args.eval_only, map_location=device)
        model.load_state_dict(state["model"])
        evaluate(model, cfg, train_ds, val_ds, run_dir, int(state["step"]), logger, final=True)
        return
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device)["model"])
        print("initialised from", args.init_from)
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    print("run dir:", run_dir)

    # reference: MSE of predicting the dataset-mean image (a model stuck there has learned nothing)
    sub = train_ds.frames[:64].float().div(255)
    print(f"mean-image MSE bound: {((sub - sub.mean((0, 1), keepdim=True)) ** 2).mean().item():.3e}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(tc.lr), weight_decay=float(tc.get("weight_decay", 0.0)))
    warm = int(tc.get("warmup_steps", 0))
    lr_at = lambda s: min(1.0, s / max(1, warm)) * (0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(
        torch.pi * min(1.0, s / steps))).item()))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(int(cfg.seed))
    gclip = float(tc.get("grad_clip", 0.0))

    # optional horizon ramp: start at train.horizon_start and reach train.horizon after horizon_ramp_steps
    h0, ramp = int(tc.get("horizon_start", H)), int(tc.get("horizon_ramp_steps", 0))
    horizon_at = lambda s: H if ramp <= 0 else int(round(h0 + (H - h0) * min(1.0, s / ramp)))

    model.train()
    t0 = t_log = time.time()
    for step in range(1, steps + 1):
        Hs = horizon_at(step)
        batch = train_ds.sample_windows(bs, K + Hs, gen)
        loss, _ = rollout_loss(model, batch, Hs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), gclip if gclip > 0 else float("inf"))
        opt.step()
        sched.step()
        if step % int(tc.log_every) == 0 or step == 1:
            rate = int(tc.log_every) / max(time.time() - t_log, 1e-9)
            t_log = time.time()
            lr = opt.param_groups[0]["lr"]
            print(f"[{step:6d}/{steps}] H={Hs} loss={loss.item():.3e} gnorm={gnorm.item():.3f} lr={lr:.2e} "
                  f"({rate:.1f} it/s, {(time.time() - t0) / 60:.1f} min)", flush=True)
            logger.log({"train/loss": loss.item(), "train/horizon": Hs, "train/grad_norm": gnorm.item(), "train/lr": lr}, step)
        if step % int(tc.eval_every) == 0 or step == steps:
            evaluate(model, cfg, train_ds, val_ds, run_dir, step, logger, final=(step == steps))
        if step % int(tc.ckpt_every) == 0 or step == steps:
            state = {"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "cfg": cfg.to_dict()}
            torch.save(state, os.path.join(run_dir, "last.pt"))
    logger.close()


if __name__ == "__main__":
    main()

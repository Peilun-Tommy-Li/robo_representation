#!/usr/bin/env python3
"""Compare the learned video model(s) with the analytic Euler-Lagrange (E-L) model on the same rollouts.

    python3 scripts/eval/eval_joint_image.py --runs runs/prr_arm_tf_v0 runs/prr_arm_tf_h40

Protocol (validation episodes, open loop, recorded actions): 10 observed frames, then `--horizon` steps.
  * learned model: encode the 10 frames, roll the Transformer on its own latents, decode.
  * E-L model:     start from the true joint state at the last observed frame, integrate, render in MuJoCo.
Metric 1, joint space: squared error of (slide, shoulder, elbow) per step. The learned model's joints come
  from a read-out network (latent -> joints) fitted on encoder latents of training frames.
Metric 2, image space: pixel MSE / RMSE per step against the recorded frames.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root

from latent_dynamics.sim.envs import ASSET_DIR, MujocoEnv  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402

from latent_dynamics.data.dataset import TrajectoryDataset  # noqa: E402
from latent_dynamics.models.el_arm import ELArm  # noqa: E402
from latent_dynamics.models.transformer_dynamics import TransformerDynamicsModel  # noqa: E402
from latent_dynamics.utils.config import Config  # noqa: E402

JOINTS = ["slide [m]", "shoulder [rad]", "elbow [rad]"]
RANGE = np.array([0.5, 2 * np.pi, 5.2])          # range of motion of each joint, for the normalised error


def joint_err(q, q_true):
    """Signed error (..., 3); the unlimited shoulder is wrapped, slide and elbow are plain differences."""
    e = np.asarray(q, np.float64) - np.asarray(q_true, np.float64)
    e[..., 1] = (e[..., 1] + np.pi) % (2 * np.pi) - np.pi
    return e


# ------------------------------------------------------------------------------------------ read-out
def targets(q):
    return torch.stack([q[..., 0] / 0.25, torch.cos(q[..., 1]), torch.sin(q[..., 1]), q[..., 2] / 2.6], -1)


def to_joints(y):
    return torch.stack([y[..., 0] * 0.25, torch.atan2(y[..., 2], y[..., 1]), y[..., 3] * 2.6], -1)


@torch.no_grad()
def encode_all(model, ds, chunk=64):
    zs = [model.encode(ds.get_windows(list(range(i, min(i + chunk, ds.n_traj))))["frames"])
          for i in range(0, ds.n_traj, chunk)]
    return torch.cat(zs, 0)                                       # (N, T, d)


def fit_readout(z, q, steps=4000, seed=0):
    """MLP latent -> (slide, cos/sin shoulder, elbow), fitted on encoder latents of real training frames."""
    torch.manual_seed(seed)
    z, y = z.flatten(0, 1), targets(q.flatten(0, 1))
    mu, sd = z.mean(0), z.std(0).clamp_min(1e-6)
    net = nn.Sequential(nn.Linear(z.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, 4)).to(z.device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(z), (4096,), device=z.device)
        loss = ((net((z[i] - mu) / sd) - y[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    return lambda zz: to_joints(net((zz - mu) / sd))


# ------------------------------------------------------------------------------------------ evaluation
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["runs/prr_arm_tf_v0", "runs/prr_arm_tf_h40"])
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--starts", type=int, nargs="+", default=[0, 40], help="window start frames in each episode")
    p.add_argument("--reference", choices=["mujoco", "el"], default="mujoco",
                   help="what errors are measured against: recorded simulator data, or the E-L rollout with limit term")
    p.add_argument("--out", default=None, help="default: runs/el_comparison (mujoco) or runs/el_comparison/ref_el")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out = args.out or ("runs/el_comparison/ref_el" if args.reference == "el" else "runs/el_comparison")
    os.makedirs(args.out, exist_ok=True)
    H = args.horizon

    models, cfg = {}, None
    for i, run in enumerate(args.runs):
        st = torch.load(os.path.join(run, "last.pt"), map_location=dev)
        cfg = Config.from_dict(st["cfg"])
        label = args.labels[i] if args.labels else f"learned, {cfg.train.horizon}-step training"
        train_ds = TrajectoryDataset(os.path.join(cfg.data.dir, "train.npz"), dev) if i == 0 else train_ds
        m = TransformerDynamicsModel(cfg.model, train_ds.action_dim, train_ds.image_size).to(dev).eval()
        m.load_state_dict(st["model"])
        models[label] = m
    val_ds = TrajectoryDataset(os.path.join(cfg.data.dir, "val.npz"), dev)
    K, dt = cfg.model.context_len, val_ds.dt
    env = MujocoEnv(**cfg.env)
    xml = os.path.join(ASSET_DIR, "prr_arm.xml")

    # the same windows for every model
    idx = list(range(val_ds.n_traj))
    wins = [val_ds.get_windows(idx, s, K + H) for s in args.starts]
    frames = torch.cat([w["frames"] for w in wins])               # (B, K+H, 3, S, S)
    actions = torch.cat([w["actions"] for w in wins])             # (B, K+H-1, A)
    states = torch.cat([w["states"] for w in wins]).double().cpu().numpy()
    q_true, x_true = states[:, K:, :3], frames[:, K:]
    B = len(frames)
    at_limit = (np.abs(q_true[..., 0]) > 0.249) | (np.abs(q_true[..., 2]) > 2.599)
    free = ~at_limit.any(1)
    print(f"{B} windows ({val_ds.n_traj} validation episodes x starts {args.starts}), {K} observed frames, "
          f"{H} predicted steps; {free.sum()} windows never touch a joint limit, "
          f"{100 * at_limit.mean():.1f}% of predicted steps are at a limit")

    res = {}                                                      # name -> dict(q (B,H,3) or None, img_se (B,H))

    def image_se(x_pred):
        return ((x_pred - x_true) ** 2).mean((2, 3, 4)).cpu().numpy()

    # --- E-L models: true joint state at the last observed frame, then integrate with the recorded actions
    def render_states(q):
        out = np.zeros((*q.shape[:2], env.image_size, env.image_size, 3), np.uint8)
        for b in range(q.shape[0]):
            for h in range(q.shape[1]):
                env.data.qpos[:] = q[b, h]
                mujoco.mj_forward(env.model, env.data)
                out[b, h] = env.render()
        return torch.from_numpy(out).to(dev).permute(0, 1, 4, 2, 3).float().div(255.0)

    el_out = {}
    a_np = actions[:, K - 1:K - 1 + H].double().cpu().numpy()
    for label, lim in (("E-L model, with joint-limit term", True), ("E-L model, no joint limits", False)):
        el = ELArm(xml, limits=lim)
        q_el, v_el = el.rollout(states[:, K - 1, :3], states[:, K - 1, 3:], a_np, dt)
        # The dataset's frames show the pose one physics step (0.01 s) before the recorded state, because the
        # simulator renders with the kinematics computed at the start of its last step. Render E-L the same way.
        el_out[label] = (q_el, render_states(q_el - el.sim_dt * v_el))
    EL_REF = "E-L model, with joint-limit term"
    if args.reference == "el":  # score everything against the E-L rollout instead of the recorded simulator data
        q_true, x_true = el_out[EL_REF][0], el_out[EL_REF][1]
        print("reference: E-L model with joint-limit term (its own error is zero by definition)")
    else:
        print("reference: recorded MuJoCo states and frames")

    # --- learned models
    readout_floor = {}
    for label, m in models.items():
        with torch.no_grad():
            z_tr = encode_all(m, train_ds)
        ro = fit_readout(z_tr, train_ds.states[..., :3])
        with torch.no_grad():
            zs, xs = [], []
            for i in range(0, B, 64):
                z = m.rollout(frames[i:i + 64, :K], actions[i:i + 64], H)
                zs.append(z)
                xs.append(m.decode(z))
            z_pred, x_pred = torch.cat(zs), torch.cat(xs)
            q_pred = ro(z_pred).double().cpu().numpy()
            q_enc = ro(torch.cat([m.encode(x_true[i:i + 64]) for i in range(0, B, 64)])).double().cpu().numpy()
        res[label] = {"q": q_pred, "img_se": image_se(x_pred)}
        readout_floor[label] = (joint_err(q_enc, q_true) ** 2).mean((0, 1))
        print(f"{label}: read-out RMSE on real validation frames (floor): "
              + ", ".join(f"{n} {np.sqrt(v):.4f}" for n, v in zip(JOINTS, readout_floor[label])))

    for label, (q_el, x_el) in el_out.items():
        if not (args.reference == "el" and label == EL_REF):
            res[label] = {"q": q_el, "img_se": image_se(x_el)}
    el = ELArm(xml)
    # --- metrics per prediction step
    summary = {"reference": args.reference, "horizon": H, "n_windows": int(B), "n_limit_free_windows": int(free.sum()), "joints": JOINTS,
               "models": {}}
    for name, r in res.items():
        e = joint_err(r["q"], q_true)
        tip = np.linalg.norm(el.tip(r["q"]) - el.tip(q_true), axis=-1)
        summary["models"][name] = {
            "joint_mse": (e ** 2).mean(0).tolist(),                              # (H, 3)
            "joint_mse_limit_free": (e[free] ** 2).mean(0).tolist(),
            "joint_mse_normalised": ((e / RANGE) ** 2).mean((0, 2)).tolist(),    # (H,) mean over joints, range units
            "tip_rmse_m": np.sqrt((tip ** 2).mean(0)).tolist(),
            "image_mse": r["img_se"].mean(0).tolist(),
            "image_mse_limit_free": r["img_se"][free].mean(0).tolist(),
        }
    summary["readout_floor_mse"] = {k: v.tolist() for k, v in readout_floor.items()}
    json.dump(summary, open(os.path.join(args.out, "results.json"), "w"), indent=1)

    hs = [h for h in (1, 5, 10, 20, 30, 50) if h <= H]
    S = summary["models"]
    print("\nMETRIC 1  joint-space RMSE per prediction step (MSE = RMSE^2; full table in results.json)")
    for j, jn in enumerate(JOINTS):
        print(f"  {jn}")
        for name in res:
            print(f"    {name:36s} " + " ".join(f"{np.sqrt(S[name]['joint_mse'][h - 1][j]):9.4f}" for h in hs))
    print("  joint MSE, each joint as a fraction of its range, mean over joints")
    for name in res:
        print(f"    {name:36s} " + " ".join(f"{S[name]['joint_mse_normalised'][h - 1]:9.2e}" for h in hs))
    print("  tip position RMSE [cm]")
    for name in res:
        print(f"    {name:36s} " + " ".join(f"{100 * S[name]['tip_rmse_m'][h - 1]:9.2f}" for h in hs))
    print("\nMETRIC 2  image-space MSE per prediction step (RMSE in brackets), pixel values in [0, 1]")
    for name in res:
        print(f"    {name:36s} " + " ".join(f"{S[name]['image_mse'][h - 1]:.2e} ({np.sqrt(S[name]['image_mse'][h - 1]):.4f})"
                                             for h in hs))
    print("  same, windows that never touch a joint limit")
    for name in res:
        print(f"    {name:36s} " + " ".join(f"{S[name]['image_mse_limit_free'][h - 1]:.2e}" for h in hs))
    print("  steps shown: " + ", ".join(map(str, hs)))
    plot(summary, args.out)
    print("wrote", args.out)


# ------------------------------------------------------------------------------------------ figures
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # fixed categorical order; baseline is neutral gray
BASELINE = "#9c9c9c"


def _style(ax, ylabel):
    ax.set_yscale("log")
    ax.set_xlabel("prediction step", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


def plot(summary, out):
    names = list(summary["models"])
    fixed = {"E-L model, with joint-limit term": SERIES[2], "E-L model, no joint limits": SERIES[3]}
    learned = [n for n in names if n.startswith("learned")]
    color = {n: (BASELINE if n.startswith("copy") else fixed.get(n) or SERIES[learned.index(n)]) for n in names}
    H = summary["horizon"]
    x = np.arange(1, H + 1)

    def lines(ax, get):
        for n in names:
            ax.plot(x, get(summary["models"][n]), color=color[n], lw=2, label=n,
                    ls="--" if n.startswith("copy") else "-")

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for j, jn in enumerate(summary["joints"]):
        lines(axes[j], lambda m: np.sqrt(np.array(m["joint_mse"])[:, j]))
        _style(axes[j], f"{jn.split(' [')[0]} RMSE, {jn.split('[')[1][:-1]}")
    lines(axes[3], lambda m: 100 * np.array(m["tip_rmse_m"]))
    _style(axes[3], "tip position RMSE, cm")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(names), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(out, "joint_space_error.png"), dpi=140, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    lines(ax, lambda m: np.sqrt(np.array(m["image_mse"])))
    _style(ax, "pixel RMSE (pixel values 0-1)")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out, "image_space_error.png"), dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

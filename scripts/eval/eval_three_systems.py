#!/usr/bin/env python3
"""One figure: open-loop prediction error over the horizon for the three systems.

Image-space RMSE per prediction step for the learned model and, where one exists, the rendered
Euler-Lagrange rollout. Reference = recorded simulator frames (validation episodes).

    python3 scripts/eval/eval_three_systems.py
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
from latent_dynamics.sim import envs as _envs  # noqa: E402,F401  (sets the GL backend before mujoco loads)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from latent_dynamics.data.dataset import TrajectoryDataset  # noqa: E402
from latent_dynamics.models.transformer_dynamics import TransformerDynamicsModel  # noqa: E402
from latent_dynamics.utils.config import load_config  # noqa: E402

SYSTEMS = [("PRR arm", "runs/prr_arm_tf_h40"),
           ("Half Cheetah", "runs/half_cheetah_fixed_tf_h40"),
           ("Double pendulum", "runs/double_pendulum_tf_h40_cont")]
H, STARTS, OUT = 50, [0, 40], "runs/three_systems"
TITLES = {"PRR arm": "Robot arm", "Half Cheetah": "Half Cheetah", "Double pendulum": "Double Pendulum"}
YMAX = 0.10   # common y-range for all panels
BLUE, GRAY = "#257de0", "#9c9c9c"


def fit_readout(z, q, ang, steps=4000):
    """MLP latent -> joint coordinates (cos/sin for unbounded angles), fitted on real training frames."""
    torch.manual_seed(0)
    ang = torch.tensor(ang, device=q.device)
    lin = ~ang
    mq, sq = q[:, lin].mean(0), q[:, lin].std(0).clamp_min(1e-6)
    y = torch.cat([(q[:, lin] - mq) / sq, torch.cos(q[:, ang]), torch.sin(q[:, ang])], 1)
    mu, sd = z.mean(0), z.std(0).clamp_min(1e-6)
    net = nn.Sequential(nn.Linear(z.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, y.shape[1])).to(z.device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.randint(0, len(z), (4096,), device=z.device)
        loss = ((net((z[i] - mu) / sd) - y[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    nl, na = int(lin.sum()), int(ang.sum())

    def read(zz):
        o = net((zz - mu) / sd)
        out = torch.zeros(*zz.shape[:-1], len(ang), device=zz.device)
        out[..., lin] = o[..., :nl] * sq + mq
        out[..., ang] = torch.atan2(o[..., nl + na:], o[..., nl:nl + na])
        return out
    return read


def joint_sq_err(q, q_true, ang):
    d = q - q_true
    a = torch.tensor(ang, device=q.device)
    d[..., a] = torch.atan2(torch.sin(d[..., a]), torch.cos(d[..., a]))
    return d ** 2


def evaluate(run, dev):
    cfg = load_config(os.path.join(run, "config.yaml"), [])
    tr = TrajectoryDataset(os.path.join(cfg.data.dir, "train.npz"), dev)
    va = TrajectoryDataset(os.path.join(cfg.data.dir, "val.npz"), dev)
    model = TransformerDynamicsModel(cfg.model, tr.action_dim, tr.image_size).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "last.pt"), map_location=dev)["model"])
    model.eval()
    nq, ang, K = tr.meta["nq"], tr.meta["angular_mask"], model.K
    with torch.no_grad():
        z_tr = torch.cat([model.encode(tr.get_windows(range(i, i + 50))["frames"]) for i in range(0, 600, 50)])
    read = fit_readout(z_tr.flatten(0, 1), tr.states[:600, :, :nq].flatten(0, 1).float(), ang)
    jse, ise, fse = [], [], []
    with torch.no_grad():
        for s in STARTS:
            for i in range(0, va.n_traj, 50):
                b = va.get_windows(range(i, min(i + 50, va.n_traj)), s, K + H)
                z = model.rollout(b["frames"][:, :K], b["actions"], H)
                q_true = b["states"][:, K:, :nq].float()
                jse.append(joint_sq_err(read(z), q_true, ang))
                fse.append(joint_sq_err(read(model.encode(b["frames"][:, K:])), q_true, ang))
                ise.append(((model.decode(z) - b["frames"][:, K:]) ** 2).mean((2, 3, 4)))
    rm = lambda x: torch.cat(x).mean(dim=(0, 2) if x[0].dim() == 3 else 0).sqrt().cpu().numpy()
    return {"joint_rmse": rm(jse).tolist(), "readout_floor": rm(fse).tolist(), "image_rmse": rm(ise).tolist(),
            "n_joint": nq, "joint_names": tr.meta["qpos_names"], "n_windows": len(STARTS) * va.n_traj}


def el_images(name, run, dev):
    """Image RMSE per step of the rendered Euler-Lagrange rollout (true joint state at the last observed frame,
    recorded actions), against the recorded frames. Returns {label: (H,) list}; empty if no E-L model exists."""
    if name == "PRR arm":   # computed by scripts/eval/eval_joint_image.py on the same 400 windows
        m = json.load(open("runs/el_comparison/results.json"))["models"]
        return {"E-L, with joint-limit term": np.sqrt(m["E-L model, with joint-limit term"]["image_mse"]).tolist(),
                "E-L, no joint limits": np.sqrt(m["E-L model, no joint limits"]["image_mse"]).tolist()}
    if name != "Double pendulum":
        return {}
    from latent_dynamics.sim import envs
    import mujoco
    from latent_dynamics.models.el_double_pendulum import ELDoublePendulum
    cfg = load_config(os.path.join(run, "config.yaml"), [])
    va = TrajectoryDataset(os.path.join(cfg.data.dir, "val.npz"), dev)
    el, env, K = ELDoublePendulum(envs.DOUBLE_PENDULUM_XML), envs.MujocoEnv("double_pendulum", image_size=va.image_size), 10
    se = []
    for s in STARTS:
        b = va.get_windows(range(va.n_traj), s, K + H)
        st = b["states"].double().cpu().numpy()
        q, _ = el.rollout(st[:, K - 1, :2], st[:, K - 1, 2:], b["actions"][:, K - 1:K - 1 + H].double().cpu().numpy(), va.dt)
        img = np.zeros((*q.shape[:2], va.image_size, va.image_size, 3), np.uint8)
        for i in range(q.shape[0]):
            for h in range(H):
                env.data.qpos[:] = q[i, h]
                mujoco.mj_forward(env.model, env.data)
                img[i, h] = env.render()
        x = torch.from_numpy(img).to(dev).permute(0, 1, 4, 2, 3).float().div(255.0)
        se.append(((x - b["frames"][:, K:]) ** 2).mean((2, 3, 4)))
    return {"E-L": torch.cat(se).mean(0).sqrt().cpu().numpy().tolist()}


COLORS = {"learned model": BLUE, "E-L": "#f47230", "E-L, with joint-limit term": "#f47230",
          "E-L, no joint limits": "#00b894"}


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = json.load(open(os.path.join(OUT, "image_rmse.json"))) if "--replot" in sys.argv else {}
    for name, run in SYSTEMS:
        if name not in res:
            res[name] = {"learned model": evaluate(run, dev)["image_rmse"], **el_images(name, run, dev)}
    json.dump(res, open(os.path.join(OUT, "image_rmse.json"), "w"), indent=1)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(12, 3.9), sharey=True)
    x = np.arange(1, H + 1)
    handles = {}
    for ax, (name, _) in zip(axes, SYSTEMS):
        for label, y in res[name].items():
            if label == "E-L, no joint limits":
                continue
            label = "E-L" if label.startswith("E-L") else label
            handles[label], = ax.plot(x, y, color=COLORS[label], lw=2)
            print(name, label, np.round([y[i] for i in (0, 9, 39, 49)], 4))
        ax.set_xlabel("prediction step")
        ax.set_title(TITLES[name], fontsize=11)
        ax.set_ylim(0, YMAX); ax.set_xlim(1, H)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    axes[0].set_ylabel("image RMSE (pixel values 0-1)")
    order = ["learned model", "E-L"]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(OUT, "image_error_three_systems.png"), dpi=160)


if __name__ == "__main__":
    main()

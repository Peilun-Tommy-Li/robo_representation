#!/usr/bin/env python3
"""Labelled prediction GIF (GT | Learned) for a trained run.

    python3 scripts/eval/make_rollout_gif.py --run_dir runs/prr_arm_tf_h40 --out docs/figures/prr_arm_pred.gif
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train"))

from latent_dynamics.data.dataset import TrajectoryDataset  # noqa: E402
from latent_dynamics.eval.visualize import rollout_gif  # noqa: E402
from latent_dynamics.models.transformer_dynamics import TransformerDynamicsModel  # noqa: E402
from latent_dynamics.utils.config import load_config  # noqa: E402
from train_transformer import long_rollout  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--run_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--traj", type=int, nargs="*", default=[0, 1, 2])
p.add_argument("--horizon", type=int, default=50)
args = p.parse_args()

cfg = load_config(os.path.join(args.run_dir, "config.yaml"), [])
dev = "cuda" if torch.cuda.is_available() else "cpu"
ds = TrajectoryDataset(os.path.join(cfg.data.dir, "val.npz"), dev)
model = TransformerDynamicsModel(cfg.model, ds.action_dim, ds.image_size).to(dev)
model.load_state_dict(torch.load(os.path.join(args.run_dir, "last.pt"), map_location=dev)["model"])
model.eval()
res = long_rollout(model, ds, args.traj, min(args.horizon, ds.traj_len - model.K))
rollout_gif(res["x_true"], res["x_pred"], args.out, fps=int(round(1.0 / ds.dt)))
print("wrote", args.out)

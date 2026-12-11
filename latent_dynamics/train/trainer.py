"""Training loop with horizon curriculum, periodic validation rollouts, checkpoints."""
import contextlib
import io
import json
import os
import time
from collections import defaultdict

import torch

from ..eval.metrics import copy_last_baseline, per_horizon_mse, rollout
from ..eval.visualize import plot_horizon_curves, rollout_gif
from .losses import compute_losses


def _to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


class ScalarLogger:
    """Scalars go to ``metrics.jsonl`` always, and to TensorBoard when it imports cleanly."""

    def __init__(self, run_dir):
        self.jsonl = open(os.path.join(run_dir, "metrics.jsonl"), "a")
        self.writer = None
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # old tensorboard builds print import noise
                from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(run_dir)
        except Exception as e:  # pragma: no cover
            print(f"tensorboard unavailable ({e}); logging to metrics.jsonl only")

    def log(self, scalars, step):
        self.jsonl.write(json.dumps({"step": step, **{k: float(v) for k, v in scalars.items()}}) + "\n")
        self.jsonl.flush()
        if self.writer is not None:
            for k, v in scalars.items():
                self.writer.add_scalar(k, float(v), step)

    def close(self):
        self.jsonl.close()
        if self.writer is not None:
            self.writer.close()


class Trainer:
    def __init__(self, cfg, model, train_ds, val_ds, run_dir, device):
        self.cfg, self.model, self.train_ds, self.val_ds = cfg, model, train_ds, val_ds
        self.run_dir, self.device = run_dir, device
        tc = cfg.train
        self.tc = tc
        self.opt = torch.optim.AdamW(model.parameters(), lr=float(tc.lr),
                                     weight_decay=float(tc.get("weight_decay", 0.0)))
        if tc.get("lr_schedule", "cosine") == "cosine":
            self.sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.opt, T_max=int(tc.steps), eta_min=float(tc.lr) * 0.05)
        else:
            self.sched = None
        self.logger = ScalarLogger(run_dir)
        self.gen = torch.Generator().manual_seed(int(cfg.seed))
        self.val_seed = int(cfg.seed) + 12345
        self.step = 0
        os.makedirs(os.path.join(run_dir, "eval"), exist_ok=True)

    # ------------------------------------------------------------------ schedule
    def horizon_at(self, step):
        """Horizon curriculum: linear ramp from horizon_min to horizon_max after the AE warm-up."""
        tc = self.tc
        h_min, h_max = int(tc.get("horizon_min", tc.horizon_max)), int(tc.horizon_max)
        step = step - int(tc.get("ae_warmup_steps", 0))
        if step <= 0:
            return h_min
        n = int(tc.get("curriculum_steps", 0))
        if n <= 0:
            return h_max
        frac = min(1.0, step / n)
        return int(round(h_min + frac * (h_max - h_min)))

    def loss_cfg_at(self, step):
        """During ``ae_warmup_steps`` only the autoencoding term is trained (ODE terms weighted 0)."""
        tc = self.tc
        if step > int(tc.get("ae_warmup_steps", 0)):
            return tc
        lw = dict(tc.loss_weights)
        lw.update(recon=0.0, latent=0.0)
        cfg = type(tc)(tc)
        cfg["loss_weights"] = type(tc)(lw)
        return cfg

    # ------------------------------------------------------------------ main loop
    def train(self):
        tc, model = self.tc, self.model
        steps, bs = int(tc.steps), int(tc.batch_size)
        model.train()
        t0, t_log = time.time(), time.time()
        for step in range(self.step + 1, steps + 1):
            self.step = step
            H = self.horizon_at(step)
            batch = _to_device(self.train_ds.sample_windows(bs, model.K + H, self.gen), self.device)
            loss, logs, _ = compute_losses(model, batch, H, self.loss_cfg_at(step))
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            gclip = float(tc.get("grad_clip", 0.0))
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), gclip) if gclip > 0 else None
            self.opt.step()
            if self.sched is not None:
                self.sched.step()

            if step % int(tc.log_every) == 0 or step == 1:
                lr = self.opt.param_groups[0]["lr"]
                rate = int(tc.log_every) / max(time.time() - t_log, 1e-9)
                t_log = time.time()
                msg = " ".join(f"{k}={v.item():.3e}" for k, v in logs.items())
                print(f"[{step:6d}/{steps}] H={H:2d} {msg} lr={lr:.2e} "
                      f"{'' if gnorm is None else f'gnorm={gnorm.item():.2f} '}({rate:.1f} it/s, "
                      f"{(time.time() - t0) / 60:.1f} min)", flush=True)
                scalars = {f"train/{k}": v.item() for k, v in logs.items()}
                scalars.update({"train/horizon": H, "train/lr": lr})
                if gnorm is not None:
                    scalars["train/grad_norm"] = gnorm.item()
                self.logger.log(scalars, step)

            if step % int(tc.eval_every) == 0 or step == steps:
                self.evaluate(step)
            if step % int(tc.ckpt_every) == 0 or step == steps:
                self.save(step)
        self.logger.close()

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def evaluate(self, step):
        model, tc, ec = self.model, self.tc, self.cfg.eval
        model.eval()
        H = int(tc.horizon_max)
        gen = torch.Generator().manual_seed(self.val_seed)
        acc = defaultdict(float)
        n_batches = 4
        for _ in range(n_batches):
            batch = _to_device(self.val_ds.sample_windows(int(tc.batch_size), model.K + H, gen), self.device)
            _, logs, _ = compute_losses(model, batch, H, tc)
            for k, v in logs.items():
                acc[k] += v.item() / n_batches
        scalars = {f"val/{k}": v for k, v in acc.items()}

        # long open-loop rollout on fixed validation trajectories (beyond the training horizon)
        eval_h = min(int(ec.horizon), self.val_ds.traj_len - model.K)
        n_traj = min(int(ec.n_traj), self.val_ds.n_traj)
        res = rollout(model, self.val_ds, range(n_traj), eval_h, device=self.device)
        mse_h = per_horizon_mse(res["x_pred"], res["x_true"]).cpu()
        base_h = copy_last_baseline(res["x_true"]).cpu()
        for h in sorted({1, 5, 10, 20, eval_h} & set(range(eval_h + 1))):
            scalars[f"rollout/mse_h{h}"] = mse_h[h].item()
        scalars["rollout/mse_mean"] = mse_h[1:].mean().item()
        scalars["rollout/baseline_mse_mean"] = base_h[1:].mean().item()
        self.logger.log(scalars, step)
        print(f"  [val@{step}] " + " ".join(f"{k}={v:.3e}" for k, v in acc.items())
              + f" | rollout H={eval_h}: mse@1={mse_h[1]:.3e} mse@{eval_h}={mse_h[-1]:.3e} "
              f"mean={mse_h[1:].mean():.3e} (copy-last baseline {base_h[1:].mean():.3e})", flush=True)

        out = os.path.join(self.run_dir, "eval")
        plot_horizon_curves({"model": mse_h.numpy(), "copy-last": base_h.numpy()},
                            os.path.join(out, f"step{step:07d}_mse.png"), ylabel="pixel MSE")
        n_gif = min(int(ec.get("n_gif", 4)), n_traj)
        rollout_gif(res["x_true"][:n_gif], res["x_pred"][:n_gif], os.path.join(out, f"step{step:07d}.gif"),
                    fps=int(round(1.0 / self.val_ds.dt)))
        model.train()

    # ------------------------------------------------------------------ checkpoints
    def save(self, step):
        state = {"step": step, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                 "cfg": self.cfg.to_dict()}
        torch.save(state, os.path.join(self.run_dir, "last.pt"))
        torch.save(state, os.path.join(self.run_dir, f"step{step:07d}.pt"))

    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.step = int(state["step"])
        if self.sched is not None:
            for _ in range(self.step):
                self.sched.step()

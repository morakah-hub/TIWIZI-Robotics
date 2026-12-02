"""Evaluate a trained world model on held-out episodes.

1. One-step error per state group (20 ms), in physical units, against the size of the true change.
2. Open-loop imagination: from a recorded state, the model is fed the recorded actions for up to
   150 steps (3 s) and never corrected. Errors against what the simulator actually did:
   joint angles (mrad, worst joint), end-effector position (mm, forward kinematics of the predicted
   joints), box position (mm). Median and 90th percentile per horizon, split by episode kind and by
   whether the box really moved (> 5 mm) during the window.
3. Ensemble spread vs actual error (does the model know when it is wrong?).

    .\\.venv\\Scripts\\python.exe -m world_model.evaluate --model checkpoints\\<run>\\model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.stats import spearmanr

from world_model.collect import ROOT, load_dataset, load_wm_config, make_plant
from world_model.model import WorldModel, pick_device
from world_model.state import BP, BV, FQ, Q, QD

DT = 0.02
GROUPS = {"joint angle (mrad)": (Q, 1e3), "joint velocity (mrad/s)": (QD, 1e3), "finger (mm)": (FQ, 1e3),
          "box position (mm)": (BP, 1e3), "box velocity (mm/s, mrad/s)": (BV, 1e3)}


class EEKinematics:
    """End-effector position from arm joint angles (MuJoCo forward kinematics on scratch data)."""

    def __init__(self, wm: dict):
        e = make_plant(wm["base"], {"object": [0.5, 0.2], "place": [0.5, -0.2]})
        self.model, self.data = e.model, mujoco.MjData(e.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.adr, self.site = e.arm_qpos_adr, e.ee_site_id

    def __call__(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, float)
        out = np.empty(q.shape[:-1] + (3,))
        flat, res = q.reshape(-1, 7), out.reshape(-1, 3)
        for i, qi in enumerate(flat):
            self.data.qpos[self.adr] = qi
            mujoco.mj_kinematics(self.model, self.data)
            res[i] = self.data.site_xpos[self.site]
        return out


def dataset_path(model: WorldModel) -> Path:
    """The model's training data: stored relative to the repository (older models: an absolute path from the
    training machine, found here by file name under datasets/)."""
    p = Path(model.extra["data"].replace("\\", "/"))
    if not p.is_absolute():
        return ROOT / p
    return p if p.exists() else ROOT / "datasets" / p.name


def held_out(model: WorldModel, data_path: Path) -> list[dict]:
    eps = load_dataset(data_path)["episodes"]
    return [eps[i] for i in model.extra["held_out_episodes"]]


def one_step_errors(model: WorldModel, episodes: list[dict], device) -> dict:
    S = np.concatenate([e["states"][:-1] for e in episodes])
    A = np.concatenate([e["actions"] for e in episodes])
    S1 = np.concatenate([e["states"][1:] for e in episodes])
    with torch.no_grad():
        s = torch.as_tensor(S, device=device).unsqueeze(0).expand(model.members, -1, -1)
        a = torch.as_tensor(A, device=device).unsqueeze(0).expand(model.members, -1, -1)
        pred = model.step(s, a).mean(0).cpu().numpy()
    out = {}
    for name, (sl, scale) in GROUPS.items():
        err = np.abs(pred[:, sl] - S1[:, sl]) * scale
        change = np.abs(S1[:, sl] - S[:, sl]) * scale
        out[name] = {"median_error": float(np.median(err)), "p99_error": float(np.percentile(err, 99)),
                     "median_true_change": float(np.median(change)),
                     "rmse_over_change_rms": float(np.sqrt((err ** 2).mean()) / max(np.sqrt((change ** 2).mean()), 1e-12))}
    return out


def windows(episodes: list[dict], H: int, per_episode: int):
    s0, acts, truth, kinds = [], [], [], []
    for ep in episodes:
        n = len(ep["actions"])
        if n < H:
            continue
        for t in np.unique(np.linspace(0, n - H, per_episode).astype(int)):
            s0.append(ep["states"][t])
            acts.append(ep["actions"][t:t + H])
            truth.append(ep["states"][t:t + H + 1])
            kinds.append(ep["kind"])
    return np.array(s0), np.array(acts), np.array(truth), np.array(kinds)


def imagine(model: WorldModel, s0, acts, device, chunk: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """-> ensemble mean [N, H+1, 33] and member states [members, N, H+1, 33]."""
    members = []
    for i in range(0, len(s0), chunk):
        r = model.rollout(torch.as_tensor(s0[i:i + chunk], device=device),
                          torch.as_tensor(acts[i:i + chunk], device=device))
        members.append(r.cpu().numpy())
    members = np.concatenate(members, axis=1)
    return members.mean(0), members


def rollout_errors(model: WorldModel, episodes: list[dict], wm: dict, device, H: int = 150) -> dict:
    s0, acts, truth, kinds = windows(episodes, H, int(wm["evaluate"]["starts_per_episode"]))
    mean, members = imagine(model, s0, acts, device)
    fk = EEKinematics(wm)
    ee_true, ee_pred = fk(truth[..., Q]), fk(mean[..., Q])
    ee_members = fk(members[..., Q])
    err = {"joint (mrad)": np.abs(mean[..., Q] - truth[..., Q]).max(-1) * 1e3,
           "end effector (mm)": np.linalg.norm(ee_pred - ee_true, axis=-1) * 1e3,
           "box (mm)": np.linalg.norm(mean[..., BP] - truth[..., BP], axis=-1) * 1e3}
    spread = np.linalg.norm(ee_members - ee_members.mean(0), axis=-1).mean(0) * 1e3  # [N, H+1] mm
    box_moved = np.linalg.norm(truth[:, :, BP] - truth[:, :1, BP], axis=-1).max(1) > 0.005
    subsets = {"all": np.ones(len(s0), bool), "explore": kinds == "explore", "pick_place": kinds == "pick_place",
               "box moved > 5 mm": box_moved, "box still": ~box_moved}
    curves, table = {}, {}
    for sub, mask in subsets.items():
        if not mask.any():
            continue
        curves[sub] = {k: {"median": np.median(v[mask], 0).tolist(), "p90": np.percentile(v[mask], 90, 0).tolist()}
                       for k, v in err.items()}
        table[sub] = {"windows": int(mask.sum())}
        for h in wm["evaluate"]["horizons"]:
            if h <= H:
                table[sub][f"{h * DT:g} s"] = {k: [float(np.median(v[mask, h])), float(np.percentile(v[mask, h], 90))]
                                               for k, v in err.items()}
    calib = {}
    for h in (10, 25, 50, 150):
        if h <= H:
            rho = spearmanr(spread[:, h], err["end effector (mm)"][:, h]).statistic
            calib[f"{h * DT:g} s"] = float(rho)
    return {"horizon_steps": H, "windows": len(s0), "table": table, "curves": curves,
            "spread_error_spearman": calib, "_err": err, "_spread": spread, "_box_moved": box_moved, "_kinds": kinds}


def plot(res: dict, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.arange(res["horizon_steps"] + 1) * DT
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [("end effector (mm)", ["explore", "pick_place"]), ("joint (mrad)", ["explore", "pick_place"]),
             ("box (mm)", ["box still", "box moved > 5 mm"])]
    colors = {"explore": "#2a6fbb", "pick_place": "#d9822b", "box still": "#2a6fbb", "box moved > 5 mm": "#c23b22"}
    for ax, (metric, subs) in zip(axes, specs):
        for sub in subs:
            if sub not in res["curves"]:
                continue
            c = res["curves"][sub][metric]
            n = res["table"][sub]["windows"]
            ax.plot(t, c["median"], color=colors[sub], label=f"{sub} median (n={n})")
            ax.plot(t, c["p90"], color=colors[sub], ls="--", alpha=0.7, label=f"{sub} 90th pct")
        ax.set_yscale("log")
        ax.set_xlabel("open-loop horizon (s)")
        ax.set_ylabel(metric)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def evaluate(model_path: Path, wm: dict, device: str = "auto", out_dir: Path | None = None) -> dict:
    dev = pick_device(device)
    model = WorldModel.load(model_path, dev)
    data = dataset_path(model)
    eps = held_out(model, data)
    res = rollout_errors(model, eps, wm, dev)
    out = {"model": model_path.name if not model_path.is_relative_to(ROOT) else str(model_path.relative_to(ROOT)),
           "data": str(data.relative_to(ROOT)) if data.is_relative_to(ROOT) else data.name, "held_out_episodes": len(eps),
           "train": {k: model.extra.get(k) for k in ("multistep", "epochs", "train_s", "device")},
           "one_step": one_step_errors(model, eps, dev),
           **{k: v for k, v in res.items() if not k.startswith("_")}}
    out_dir = out_dir or ROOT / "results" / "v0.9" / model_path.parent.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(json.dumps(out, indent=1))
    label = "multi-step" if model.extra.get("multistep") else "one-step"
    plot(res, out_dir / "horizon.png", f"Learned dynamics model ({label} training): open-loop error vs horizon, held-out episodes")
    return out


def summary(out: dict) -> str:
    lines = [f"held-out episodes: {out['held_out_episodes']}, windows: {out['windows']}", "one-step (20 ms):"]
    for k, v in out["one_step"].items():
        lines.append(f"  {k:28s} median err {v['median_error']:.3g}  (median true change {v['median_true_change']:.3g}), "
                     f"rmse/change {v['rmse_over_change_rms']:.3f}")
    lines.append("open loop, median [90th pct]:")
    for sub, row in out["table"].items():
        lines.append(f"  {sub} (n={row['windows']}):")
        for h, vals in row.items():
            if h == "windows":
                continue
            lines.append(f"    {h:>6}: " + ", ".join(f"{k} {m:.3g} [{p:.3g}]" for k, (m, p) in vals.items()))
    lines.append(f"ensemble spread vs EE error (Spearman): {out['spread_error_spearman']}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "world_model.yaml"))
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    out = evaluate(Path(args.model), load_wm_config(args.config), args.device)
    print(summary(out))


if __name__ == "__main__":
    main()

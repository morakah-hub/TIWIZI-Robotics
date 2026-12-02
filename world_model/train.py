"""Train the ensemble world model on a collected dataset.

Episodes (not single steps) are split into training and held-out sets, so evaluation never sees a
trajectory the model was trained on. Each ensemble member draws its own bootstrap batches.

Loss: mean squared error of the normalized 20 ms state change (one-step). With --multistep H > 0 the
model is also unrolled H steps on its own predictions and the normalized state error along the way
is added (targets long-horizon drift; ~H times the cost, a GPU job: docs/GPU_RUNBOOK.md).

    .\\.venv\\Scripts\\python.exe -m world_model.train [--data datasets\\wm_v1.npz] [--device auto]
        [--epochs 40] [--multistep 0] [--hidden 512] [--layers 4] [--name NAME]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from world_model.collect import ROOT, load_dataset, load_wm_config
from world_model.model import WorldModel, pick_device


def split_episodes(n_episodes: int, kinds: list[str], share: float, seed: int) -> np.ndarray:
    """Held-out episode indices, the same share of each kind."""
    rng = np.random.default_rng(seed)
    held = []
    for kind in sorted(set(kinds)):
        idx = np.array([i for i in range(n_episodes) if kinds[i] == kind])
        rng.shuffle(idx)
        held.extend(idx[:max(1, int(round(share * len(idx))))].tolist())
    return np.array(sorted(held), dtype=int)


class Transitions:
    """Episodes flattened for training: states S (with each episode's final state), actions A, and
    for every action its state index, so (S[si], A[ai], S[si + 1]) is one transition."""

    def __init__(self, episodes: list[dict], device):
        S, A, si = [], [], []
        base = 0
        self.starts = []  # (state index, action index, steps available) per episode
        for ep in episodes:
            n = len(ep["actions"])
            S.append(ep["states"][:n + 1])
            A.append(ep["actions"])
            si.append(base + np.arange(n))
            self.starts.append((base, sum(len(a) for a in A[:-1]), n))
            base += n + 1
        self.S = torch.as_tensor(np.concatenate(S), dtype=torch.float32, device=device)
        self.A = torch.as_tensor(np.concatenate(A), dtype=torch.float32, device=device)
        self.si = torch.as_tensor(np.concatenate(si), dtype=torch.long, device=device)
        self.n = len(self.si)

    def window_starts(self, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx, a_idx = [], []
        for s0, a0, n in self.starts:
            if n >= horizon:
                s_idx.append(s0 + np.arange(n - horizon + 1))
                a_idx.append(a0 + np.arange(n - horizon + 1))
        dev = self.S.device
        return (torch.as_tensor(np.concatenate(s_idx), device=dev), torch.as_tensor(np.concatenate(a_idx), device=dev))


def normalization(tr: Transitions):
    S, si = tr.S, tr.si
    d = S[si + 1] - S[si]
    return S[si].mean(0), S[si].std(0), d.mean(0), d.std(0)


def one_step_loss(model: WorldModel, tr: Transitions, idx: torch.Tensor) -> torch.Tensor:
    """idx: [members, batch] action indices."""
    si = tr.si[idx]
    s, a, s1 = tr.S[si], tr.A[idx], tr.S[si + 1]
    target = ((s1 - s) - model.d_mean) / model.d_std
    return torch.mean((model(s, a) - target) ** 2)


def multistep_loss(model: WorldModel, tr: Transitions, s_idx: torch.Tensor, a_idx: torch.Tensor, H: int) -> torch.Tensor:
    """s_idx, a_idx: [members, batch] window starts; unroll H steps on the model's own predictions."""
    s = tr.S[s_idx]
    loss = 0.0
    for k in range(H):
        s = model.step(s, tr.A[a_idx + k])
        loss = loss + torch.mean(((s - tr.S[s_idx + k + 1]) / model.s_std) ** 2)
    return loss / H


@torch.no_grad()
def validate(model: WorldModel, tr: Transitions, horizon: int = 25, max_windows: int = 2000) -> dict:
    model.eval()
    one = []
    for chunk in torch.split(torch.arange(tr.n, device=tr.S.device), 8192):
        idx = chunk.unsqueeze(0).expand(model.members, -1)
        one.append(one_step_loss(model, tr, idx).item() * len(chunk))
    s_idx, a_idx = tr.window_starts(horizon)
    sel = torch.linspace(0, len(s_idx) - 1, min(max_windows, len(s_idx)), device=s_idx.device).long()
    s_idx, a_idx = s_idx[sel], a_idx[sel]
    s = tr.S[s_idx].unsqueeze(0).expand(model.members, -1, -1)
    for k in range(horizon):
        s = model.step(s, tr.A[a_idx + k].unsqueeze(0).expand(model.members, -1, -1))
    err = ((s.mean(0) - tr.S[s_idx + horizon]) / model.s_std) ** 2
    model.train()
    return {"one_step_mse": sum(one) / tr.n, f"rollout{horizon}_state_mse": err.mean().item()}


def train(wm: dict, data_path: Path, device: str, epochs: int, multistep: int, name: str, log=print) -> Path:
    cfg_t, cfg_m = wm["train"], wm["model"]
    torch.manual_seed(int(cfg_t["seed"]))
    dev = pick_device(device)
    ds = load_dataset(data_path)
    eps = ds["episodes"]
    held = split_episodes(len(eps), [e["kind"] for e in eps], float(wm["collect"]["holdout_share"]), int(cfg_t["seed"]))
    held_set = set(held.tolist())
    train_eps = [e for i, e in enumerate(eps) if i not in held_set]
    val_eps = [e for i, e in enumerate(eps) if i in held_set]
    tr, va = Transitions(train_eps, dev), Transitions(val_eps, dev)
    model = WorldModel(int(cfg_m["ensemble"]), int(cfg_m["hidden"]), int(cfg_m["layers"])).to(dev)
    model.set_normalization(*normalization(tr))
    E, B = model.members, int(cfg_t["batch_size"])
    steps = max(1, tr.n // B)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg_t["lr"]), weight_decay=float(cfg_t["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    if multistep:
        ws, wa = tr.window_starts(multistep)
        Bm = max(1, B // 4)
    log(f"device {dev}; train {tr.n} transitions ({len(train_eps)} episodes), held out {va.n} ({len(val_eps)}); "
        f"{epochs} epochs x {steps} steps, batch {B} per member, multistep {multistep}")
    history, t0 = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        te = time.perf_counter()
        total = 0.0
        for _ in range(steps):
            idx = torch.randint(0, tr.n, (E, B), device=dev)
            loss = one_step_loss(model, tr, idx)
            if multistep:
                w = torch.randint(0, len(ws), (E, Bm), device=dev)
                loss = loss + float(cfg_t["multistep_weight"]) * multistep_loss(model, tr, ws[w], wa[w], multistep)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        row = {"epoch": epoch, "train_loss": total / steps, **validate(model, va), "epoch_s": time.perf_counter() - te}
        history.append(row)
        log(f"epoch {epoch:3d}  train {row['train_loss']:.5f}  val 1-step {row['one_step_mse']:.5f}  "
            f"val 25-step {row['rollout25_state_mse']:.4f}  {row['epoch_s']:.1f} s")
    out = ROOT / cfg_t["output_dir"] / name
    rel = data_path.resolve().relative_to(ROOT).as_posix() if data_path.resolve().is_relative_to(ROOT) else data_path.name
    extra = {"data": rel, "held_out_episodes": held.tolist(), "multistep": multistep, "epochs": epochs,
             "history": history, "train_s": time.perf_counter() - t0, "device": str(dev),
             "torch": torch.__version__, "python": platform.python_version(),
             "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "dataset_meta": ds["meta"]}
    model.save(out / "model.pt", extra)
    (out / "train_log.json").write_text(json.dumps({k: v for k, v in extra.items()}, indent=1))
    log(f"saved {out / 'model.pt'} after {extra['train_s']:.0f} s")
    return out / "model.pt"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "world_model.yaml"))
    p.add_argument("--data")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--multistep", type=int)
    p.add_argument("--name")
    p.add_argument("--hidden", type=int, help="hidden units per layer (default: config)")
    p.add_argument("--layers", type=int, help="hidden layers (default: config)")
    args = p.parse_args()
    wm = load_wm_config(args.config)
    for key in ("hidden", "layers"):
        if getattr(args, key):
            wm["model"][key] = getattr(args, key)
    data = Path(args.data or wm["collect"]["output"])
    data = data if data.is_absolute() else ROOT / data
    epochs = args.epochs or int(wm["train"]["epochs"])
    multistep = int(wm["train"]["multistep"] if args.multistep is None else args.multistep)
    name = args.name or f"wm_{'h%d' % multistep if multistep else 'onestep'}_{time.strftime('%Y%m%d_%H%M%S')}"
    train(wm, data, args.device, epochs, multistep, name)


if __name__ == "__main__":
    main()

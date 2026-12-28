#!/usr/bin/env python3
"""Export held-out MuJoCo Panda world-model rollouts to robot-data.js.

Run with the robotics-lab virtual environment, e.g.:
    ~/robotics-lab/.venv/bin/python export_panda.py [path/to/robotics-lab]

Notes:
- Ground truth is MuJoCo simulator state only.
- pick_place clips use the contiguous 1.00 s window around greatest cumulative
  box displacement (explicit selection bias toward active manipulation).
- explore clips use the middle 1.00 s window of the episode.
- spread is ensemble RMS 3D spatial disagreement at the hand site in mm
  (not calibrated uncertainty).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

torch.set_num_threads(1)

MODEL_NAME = "wm_big_onestep"
DT = 0.02
N_STEPS = 50
N_FRAMES = 51
CLIPS_PER_KIND = 6
STATE_DIM = 33
ACT_DIM = 8
ENSEMBLE_SIZE = 5
N_POINTS = 9


def resolve_repo(argv: list[str]) -> Path:
    root = Path(argv[1]).expanduser().resolve() if len(argv) > 1 else (Path.home() / "robotics-lab").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"robotics-lab repo not found: {root}")
    return root


def get_episode_kind(ep: dict, ep_id: int) -> str:
    for key in ("kind", "task", "mode", "policy", "type", "episode_type"):
        if key in ep and ep[key] is not None:
            val = ep[key].item() if hasattr(ep[key], "item") else ep[key]
            if isinstance(val, bytes):
                val = val.decode("utf-8")
            return str(val).strip()
    raise KeyError(f"Episode {ep_id} missing kind metadata; keys={sorted(ep.keys())}")


def select_window(states: np.ndarray, actions: np.ndarray, kind: str) -> tuple[int, float]:
    max_start = min(states.shape[0] - N_FRAMES, actions.shape[0] - N_STEPS)
    if max_start < 0:
        raise ValueError(f"Episode too short: states={states.shape}, actions={actions.shape}")
    if kind == "pick_place":
        # Selection bias: pick contiguous 1.00 s window maximizing cumulative box displacement.
        box = states[: max_start + N_FRAMES, 18:21]
        step_disp = np.linalg.norm(np.diff(box, axis=0), axis=1)
        cs = np.concatenate(([0.0], np.cumsum(step_disp)))
        win_disp = cs[N_STEPS:] - cs[:-N_STEPS]
        mx = float(win_disp.max())
        best = np.flatnonzero(win_disp >= mx - 1e-9)
        start = int(best[len(best) // 2])
        return start, float(win_disp[start])
    if kind == "explore":
        start = max_start // 2
        box = states[start : start + N_FRAMES, 18:21]
        disp = float(np.linalg.norm(np.diff(box, axis=0), axis=1).sum())
        return start, disp
    raise ValueError(f"Unsupported episode kind: {kind!r}")


def build_joint_ids(fk) -> np.ndarray:
    qpos_to_jnt = {int(adr): j for j, adr in enumerate(fk.model.jnt_qposadr)}
    arm_adr = [int(a) for a in np.asarray(fk.adr).ravel()]
    if len(arm_adr) != 7:
        raise ValueError(f"Expected 7 arm qpos indices in fk.adr, got {len(arm_adr)}")
    missing = [a for a in arm_adr if a not in qpos_to_jnt]
    if missing:
        raise KeyError(f"Arm qpos indices missing from model.jnt_qposadr: {missing}")
    return np.array([qpos_to_jnt[a] for a in arm_adr], dtype=np.intp)


def states_to_poses(fk, joint_ids: np.ndarray, states: np.ndarray) -> np.ndarray:
    poses = np.empty((states.shape[0], N_POINTS, 3), dtype=np.float64)
    mujoco.mj_resetData(fk.model, fk.data)
    for t in range(states.shape[0]):
        fk.data.qpos[fk.adr] = states[t, :7]
        mujoco.mj_kinematics(fk.model, fk.data)
        poses[t, :7] = fk.data.xanchor[joint_ids]
        poses[t, 7] = fk.data.site_xpos[fk.site]
        poses[t, 8] = states[t, 18:21]
    if not np.all(np.isfinite(poses)):
        raise ValueError("Non-finite XYZ values produced by forward kinematics")
    return poses


def round_frames(arr: np.ndarray, ndigits: int = 5) -> list:
    return [[[round(float(c), ndigits) + 0.0 for c in pt] for pt in frame] for frame in arr]


def round_vec(arr: np.ndarray, ndigits: int = 3) -> list[float]:
    return [round(float(v), ndigits) + 0.0 for v in arr]


def main() -> None:
    root = resolve_repo(sys.argv)
    out_path = Path(__file__).resolve().parent / "robot-data.js"
    if out_path == root or root in out_path.parents:
        raise RuntimeError(f"Refusing to write inside robotics-lab repo: {out_path}")

    sys.path.insert(0, str(root))
    from world_model.collect import load_dataset, load_wm_config
    from world_model.evaluate import EEKinematics
    from world_model.model import WorldModel

    ckpt_path = root / "checkpoints" / MODEL_NAME / "model.pt"
    ds_path = root / "datasets" / "wm_v1.npz"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not ds_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {ds_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = WorldModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    held_out = [int(i) for i in ckpt["extra"]["held_out_episodes"]]
    if not held_out:
        raise RuntimeError("Checkpoint has empty held_out_episodes")

    episodes = load_dataset(ds_path)["episodes"]
    picked: dict[str, list[dict]] = {"pick_place": [], "explore": []}
    seen_kinds: dict[str, int] = {}
    short_skipped = 0

    for ep_id in held_out:
        ep = episodes[ep_id]
        kind = get_episode_kind(ep, ep_id)
        seen_kinds[kind] = seen_kinds.get(kind, 0) + 1
        if kind not in picked or len(picked[kind]) >= CLIPS_PER_KIND:
            continue
        states = np.asarray(ep["states"], dtype=np.float64)
        actions = np.asarray(ep["actions"], dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != STATE_DIM:
            raise ValueError(f"Episode {ep_id} invalid states shape {states.shape}")
        if actions.ndim != 2 or actions.shape[1] != ACT_DIM:
            raise ValueError(f"Episode {ep_id} invalid actions shape {actions.shape}")
        if states.shape[0] < N_FRAMES or actions.shape[0] < N_STEPS:
            short_skipped += 1
            continue
        start, box_disp = select_window(states, actions, kind)
        win_states = states[start : start + N_FRAMES]
        win_actions = actions[start : start + N_STEPS]
        if not (np.all(np.isfinite(win_states)) and np.all(np.isfinite(win_actions))):
            raise ValueError(f"Episode {ep_id} contains non-finite state/action data")
        picked[kind].append(
            {
                "id": ep_id,
                "kind": kind,
                "start": start,
                "box_disp_mm": box_disp * 1000.0,
                "truth_states": win_states,
                "actions": win_actions,
            }
        )
        if all(len(v) == CLIPS_PER_KIND for v in picked.values()):
            break

    for kind in ("pick_place", "explore"):
        if len(picked[kind]) < CLIPS_PER_KIND:
            raise RuntimeError(
                f"Need {CLIPS_PER_KIND} held-out {kind!r} episodes (>= {N_FRAMES} states), "
                f"found {len(picked[kind])}; seen_kinds={seen_kinds}, short_skipped={short_skipped}"
            )

    selected = picked["pick_place"] + picked["explore"]
    batch = len(selected)
    s0 = torch.tensor(np.stack([c["truth_states"][0] for c in selected]), dtype=torch.float32)
    rec_actions = torch.tensor(np.stack([c["actions"] for c in selected]), dtype=torch.float32)

    with torch.no_grad():
        pred_t = model.rollout(s0, rec_actions)
    pred_np = pred_t.detach().cpu().numpy()
    if pred_np.shape != (ENSEMBLE_SIZE, batch, N_FRAMES, STATE_DIM):
        raise ValueError(f"Unexpected rollout shape {pred_np.shape}")
    if not np.all(np.isfinite(pred_np)):
        raise ValueError("Non-finite values in model rollout predictions")

    fk = EEKinematics(load_wm_config())
    joint_ids = build_joint_ids(fk)

    clips: list[dict] = []
    diag_rows: list[dict] = []
    for b, item in enumerate(selected):
        truth_poses = states_to_poses(fk, joint_ids, item["truth_states"])
        ens_poses = np.stack(
            [states_to_poses(fk, joint_ids, pred_np[m, b]) for m in range(ENSEMBLE_SIZE)],
            axis=0,
        )
        pred_mean = ens_poses.mean(axis=0)
        hand_ens = ens_poses[:, :, 7, :]
        hand_mean = hand_ens.mean(axis=0, keepdims=True)
        spread_mm = np.sqrt(np.mean(np.sum((hand_ens - hand_mean) ** 2, axis=-1), axis=0)) * 1000.0

        hand_err_mm = np.linalg.norm(pred_mean[:, 7] - truth_poses[:, 7], axis=-1) * 1000.0
        box_err_mm = np.linalg.norm(pred_mean[:, 8] - truth_poses[:, 8], axis=-1) * 1000.0

        clip = {
            "id": int(item["id"]),
            "kind": item["kind"],
            "start": int(item["start"]),
            "truth": round_frames(truth_poses),
            "pred": round_frames(pred_mean),
            "spread": round_vec(spread_mm),
        }
        if len(clip["truth"]) != N_FRAMES or len(clip["pred"]) != N_FRAMES or len(clip["spread"]) != N_FRAMES:
            raise AssertionError("Frame count mismatch")
        clips.append(clip)
        diag_rows.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "start": item["start"],
                "box_disp_mm": item["box_disp_mm"],
                "hand_err_end_mm": float(hand_err_mm[-1]),
                "hand_err_max_mm": float(hand_err_mm.max()),
                "box_err_end_mm": float(box_err_mm[-1]),
                "spread_end_mm": float(spread_mm[-1]),
                "spread_max_mm": float(spread_mm.max()),
            }
        )

    payload = {"model": MODEL_NAME, "dt": DT, "clips": clips}
    blob = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    header = (
        "// Team TIWIZI Lookahead | simulator-only ground truth | open-loop 5-member ensemble rollout\n"
        "// SELECTION BIAS: pick_place clips target peak 1.00 s cumulative box displacement; "
        "explore clips use episode midpoint.\n"
        "// spread = ensemble RMS hand spatial disagreement in mm (not calibrated uncertainty).\n"
    )
    out_path.write_text(f"{header}window.PANDA={blob};\n", encoding="utf-8")

    print(f"repo: {root}")
    print(f"checkpoint: {ckpt_path} | dataset: {ds_path}")
    print(f"held_out_total={len(held_out)} selected={len(clips)} short_skipped={short_skipped}")
    print("note: pick_place windows have selection bias (peak 1.00 s box displacement); truth is simulator-only")
    print("note: spread is ensemble RMS hand disagreement in mm (not calibrated uncertainty)")
    print(f"{'id':>5} {'kind':<10} {'start':>5} {'boxDisp':>8} {'handEnd':>8} {'handMax':>8} {'boxEnd':>8} {'sprEnd':>8} {'sprMax':>8} (mm)")
    for r in diag_rows:
        print(
            f"{r['id']:5d} {r['kind']:<10} {r['start']:5d} "
            f"{r['box_disp_mm']:8.1f} {r['hand_err_end_mm']:8.1f} {r['hand_err_max_mm']:8.1f} "
            f"{r['box_err_end_mm']:8.1f} {r['spread_end_mm']:8.1f} {r['spread_max_mm']:8.1f}"
        )
    for kind in ("pick_place", "explore"):
        rows = [r for r in diag_rows if r["kind"] == kind]
        print(
            f"mean[{kind:<10}] handEnd={np.mean([r['hand_err_end_mm'] for r in rows]):.1f} mm "
            f"handMax={np.mean([r['hand_err_max_mm'] for r in rows]):.1f} mm "
            f"sprEnd={np.mean([r['spread_end_mm'] for r in rows]):.1f} mm "
            f"sprMax={np.mean([r['spread_max_mm'] for r in rows]):.1f} mm"
        )
    print(f"wrote: {out_path} ({out_path.stat().st_size:,} bytes, strict JSON verified)")


if __name__ == "__main__":
    main()

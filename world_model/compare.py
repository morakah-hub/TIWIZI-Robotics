"""Reaching with the learned model vs. true physics: the same targets and seeds for every controller.

Controllers (all on the torque-actuated Panda, the same plant, scene and reference trajectories):
  torque_mpc    v0.4 torque MPC: QP on a linearization of MuJoCo's true dynamics (+ observer)
  torque_ctc    computed-torque control with MuJoCo's true inverse dynamics
  learned_mppi  MPPI planning only with the learned world model (world_model/mppi.py)

Each seed draws `targets` random end-effector targets (configs/reach.yaml timing: feasibility-checked
minimum-jerk moves + 1.5 s hold), resolved by the same IK. Metrics from the simulated robot:
final end-effector error at the end of each hold, max/RMS joint tracking error, torque saturation,
controller update time. A reach succeeds if the final error is below `success_mm`.

    .\\.venv\\Scripts\\python.exe -m world_model.compare --model checkpoints\\<run>\\model.pt [--seeds 5]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

from controllers.torque_mpc import TorqueMPCController
from simulation.runner import SimulationRunner, load_config
from world_model.collect import ROOT, load_wm_config
from world_model.mppi import LearnedMPPIController

CONTROLLERS = ("torque_mpc", "torque_ctc", "learned_mppi")


def random_targets(seed: int, n: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{"name": f"s{seed}_t{i}", "position": [float(rng.uniform(0.35, 0.60)), float(rng.uniform(-0.35, 0.35)),
                                                  float(rng.uniform(0.55, 0.85))]} for i in range(n)]


def make_config(kind: str, targets: list[dict], wm: dict, model_path: Path, device: str = "cpu") -> dict:
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "reach.yaml"))
    cfg["environment"] = "pick_place"  # the scene the model was trained in (box resting on the table)
    for key in ("robot", "physics"):  # and the same plant: gripper servo and contact solver
        if wm["base"].get(key):
            cfg[key] = copy.deepcopy(wm["base"][key])
    cfg["task"]["targets"] = targets
    cfg["controller"]["type"] = kind
    if kind == "learned_mppi":
        cfg["controller"]["learned_mppi"] = {"model": str(model_path), "device": device, **wm["mppi"]}
    return cfg


def run_one(kind: str, targets: list[dict], wm: dict, model_path: Path, success_mm: float, device: str = "cpu") -> dict:
    runner = SimulationRunner(make_config(kind, targets, wm, model_path, device))
    e, task = runner.engine, runner.task
    hold_ends = {round(task.hold_end_time(p) / e.dt): p for p in task.plans}
    n = int(round(task.duration / e.dt))
    lim = np.abs(e.model.actuator_forcerange[e.arm_actuator_ids]).max(axis=1)
    q_err_max, q_err_sq, sat, finals, ok = 0.0, 0.0, 0, [], True
    t0 = time.perf_counter()
    for i in range(1, n + 1):
        runner.step()
        q = e.arm_qpos()
        if not np.all(np.isfinite(q)):
            ok = False
            break
        err = float(np.abs(q - task.reference(e.time).q).max())
        q_err_max, q_err_sq = max(q_err_max, err), q_err_sq + err * err
        sat += int(np.any(np.abs(e.arm_actuator_force()) >= 0.999 * lim))
        if i in hold_ends:
            plan = hold_ends[i]
            finals.append(float(np.linalg.norm(e.forward_kinematics(q) - plan.position)))
    wall = time.perf_counter() - t0
    ctrl = runner.controller
    if isinstance(ctrl, LearnedMPPIController):
        timing = ctrl.stats()
    elif isinstance(ctrl, TorqueMPCController):
        s = ctrl.stats.summary(ctrl.control_period)
        timing = {"updates": s["updates"], "update_ms_mean": s["update_time_mean_ms"],
                  "update_ms_p95": s["update_time_p95_ms"], "update_ms_max": s["update_time_max_ms"]}
    else:
        timing = {"updates": None, "update_ms_mean": None}
    finals_mm = [1e3 * f for f in finals]
    return {"controller": kind, "targets": len(task.plans), "rejected": len(task.rejected), "finite": ok,
            "final_error_mm": finals_mm, "successes": int(sum(f < success_mm for f in finals_mm)) if ok else 0,
            "joint_err_max_mrad": 1e3 * q_err_max, "joint_err_rms_mrad": 1e3 * np.sqrt(q_err_sq / max(i, 1)),
            "saturation_share": sat / max(i, 1), "wall_s": wall, "sim_s": i * e.dt, **timing}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "world_model.yaml"))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--first-seed", type=int, default=10,
                   help="seeds first-seed .. first-seed + seeds - 1 (the MPPI settings were tuned on seed 0)")
    p.add_argument("--targets", type=int, default=3)
    p.add_argument("--success-mm", type=float, default=5.0)
    p.add_argument("--controllers", nargs="+", default=list(CONTROLLERS))
    p.add_argument("--device", default="cpu", help="device of the learned model in MPPI (cpu | cuda)")
    p.add_argument("--mppi", nargs="*", default=[], metavar="KEY=VALUE",
                   help="overrides of the config's mppi section, e.g. samples=1024 temperature=0.05")
    p.add_argument("--output")
    args = p.parse_args()
    wm = load_wm_config(args.config)
    for item in args.mppi:
        key, _, value = item.partition("=")
        wm["mppi"][key] = yaml.safe_load(value)
    model_path = Path(args.model).resolve()
    rows = []
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        targets = random_targets(1000 + seed, args.targets)
        for kind in args.controllers:
            r = run_one(kind, targets, wm, model_path, args.success_mm, args.device)
            r["seed"] = seed
            rows.append(r)
            fe = ", ".join(f"{f:.2f}" for f in r["final_error_mm"])
            print(f"seed {seed} {kind:13s} success {r['successes']}/{r['targets']}  final [{fe}] mm  "
                  f"max joint err {r['joint_err_max_mrad']:.2f} mrad  update {r.get('update_ms_mean') or 0:.1f} ms  "
                  f"wall {r['wall_s']:.1f} s", flush=True)
    summary = {}
    for kind in args.controllers:
        rs = [r for r in rows if r["controller"] == kind]
        fin = np.array([f for r in rs for f in r["final_error_mm"]])
        upd = [r["update_ms_mean"] for r in rs if r.get("update_ms_mean") is not None]
        summary[kind] = {"reaches": int(sum(r["targets"] for r in rs)), "successes": int(sum(r["successes"] for r in rs)),
                         "final_error_mm_median": float(np.median(fin)) if fin.size else None,
                         "final_error_mm_max": float(fin.max()) if fin.size else None,
                         "joint_err_max_mrad_median": float(np.median([r["joint_err_max_mrad"] for r in rs])),
                         "joint_err_rms_mrad_median": float(np.median([r["joint_err_rms_mrad"] for r in rs])),
                         "saturation_share_mean": float(np.mean([r["saturation_share"] for r in rs])),
                         "update_ms_mean": float(np.mean(upd)) if upd else None,
                         "wall_s_per_sim_s": float(sum(r["wall_s"] for r in rs) / sum(r["sim_s"] for r in rs))}
    out = Path(args.output or ROOT / "results" / "v0.9" / model_path.parent.name / "compare.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else model_path.name,
                               "success_mm": args.success_mm, "mppi": wm["mppi"], "summary": summary, "runs": rows}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

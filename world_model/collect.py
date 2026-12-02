"""Collect (state, action, next state) data for the learned dynamics model.

Two kinds of episodes, both in the v0.6 pick-and-place plant (same gripper, contact solver and box):

- explore: computed-torque control (inverse dynamics of the contact-free controller model + PD)
  tracks random joint waypoints; Ornstein-Uhlenbeck noise is added to the torque. The torque is held
  for each 20 ms model step, so the logged action is exactly what the motors applied.
- pick_place: the v0.6 supervisor with torque MPC (observer on, torque held 20 ms) on random cases,
  with small torque noise added by a wrapper; failures (drops, misses) are kept: they are data too.

Everything is moved by mj_step; nothing is written to qpos after the initial reset.

    .\\.venv\\Scripts\\python.exe -m world_model.collect [--config configs\\world_model.yaml] [--quick]
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from controllers.base import Controller
from controllers.dynamics import ArmInverseDynamics
from robots.panda import Panda
from simulation.engine import SimulationEngine
from simulation.manipulation import PickPlaceEpisode, apply_physics, case_overrides
from simulation.runner import load_config
from world_model.state import ACTION_DIM, STATE_DIM, StateIO, normalize_action

ROOT = Path(__file__).resolve().parent.parent


def load_wm_config(path: str | Path | None = None) -> dict:
    """World-model config with the base (plant) config loaded into wm["base"]."""
    path = Path(path or ROOT / "configs" / "world_model.yaml")
    wm = load_config(path)
    wm["base"] = load_config(path.parent / wm["base_config"])
    return wm


def physics_substeps(wm: dict) -> int:
    dt = float(wm["base"].get("physics", {}).get("timestep", 0.002))
    n = int(round(float(wm["control_period"]) / dt))
    assert abs(n * dt - float(wm["control_period"])) < 1e-9
    return n


class OUNoise:
    """Ornstein-Uhlenbeck noise per joint, sampled once per model step."""

    def __init__(self, rng, std: np.ndarray, corr_time: float, period: float):
        self.rng, self.std = rng, np.asarray(std, float)
        self.a = float(np.exp(-period / max(corr_time, 1e-6)))
        self.x = np.zeros_like(self.std)

    def __call__(self) -> np.ndarray:
        self.x = self.a * self.x + np.sqrt(1 - self.a ** 2) * self.std * self.rng.standard_normal(self.std.shape)
        return self.x


def sample_case(rng, spec: dict, name: str) -> dict:
    """Random object / place position (opposite sides of the table centre line), mass, scene."""
    side = rng.choice([-1.0, 1.0])
    x0, x1 = spec.get("object_x", [0.42, 0.60])
    y0, y1 = spec.get("object_y", [0.13, 0.28])
    case = {"name": name, "object": [rng.uniform(x0, x1), side * rng.uniform(y0, y1)],
            "place": [rng.uniform(x0, x1), -side * rng.uniform(y0, y1)],
            "mass": float(rng.uniform(*spec.get("mass", [0.15, 1.15]))), "seed": int(rng.integers(1 << 30))}
    if rng.random() < spec.get("obstacle_share", 0.5):
        case["environment"] = "pick_place_obstacle"
    return case


class MinJerkWaypoints:
    """Random joint waypoints around a home pose, joined by minimum-jerk moves within speed limits."""

    def __init__(self, rng, home, lo, hi, offsets, v_max, speed_fraction: float, duration: float):
        self.segments = []
        t, q = 0.0, np.asarray(home, float)
        while t < duration:
            target = np.clip(home + rng.uniform(-1, 1, 7) * offsets, lo + 0.1, hi - 0.1)
            # min-jerk peak speed = 1.875 * distance / T
            T = max(0.5, float(np.max(1.875 * np.abs(target - q) / (speed_fraction * v_max))))
            T *= rng.uniform(1.0, 2.0)
            self.segments.append((t, t + T, q, target))
            t += T
            hold = rng.uniform(0.0, 0.6)
            self.segments.append((t, t + hold, target, target))
            t, q = t + hold, target

    def __call__(self, t: float):
        for t0, t1, a, b in self.segments:
            if t <= t1:
                break
        T = max(t1 - t0, 1e-9)
        s = np.clip((t - t0) / T, 0.0, 1.0)
        p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
        dp = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
        ddp = (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2
        if t1 == t0:
            dp = ddp = 0.0
        d = b - a
        return a + p * d, dp * d, ddp * d


def make_plant(base: dict, case: dict) -> SimulationEngine:
    pp, rob = base["pick_place"], base.get("robot") or {}
    e = SimulationEngine(case.get("environment", base["environment"]),
                         Panda(actuation="torque", gripper_stiffness=rob.get("gripper_stiffness"),
                               gripper_damping=rob.get("gripper_damping")),
                         case_overrides(pp, case))
    apply_physics(e.model, base.get("physics"))
    return e


def run_explore(wm: dict, seed: int) -> dict:
    """One exploration episode -> {"states": (T+1, 33), "actions": (T, 8), ...}."""
    rng = np.random.default_rng(seed)
    spec, base = wm["collect"]["explore"], wm["base"]
    pp = base["pick_place"]
    case = sample_case(rng, {**wm["collect"]["pick_place"], "obstacle_share": spec["obstacle_share"]}, f"explore_{seed}")
    e = make_plant(base, case)
    home = np.asarray(pp["start"], float)
    e.reset(home)
    io = StateIO.from_engine(e)
    dyn = ArmInverseDynamics(e.contact_free_model(), e.data, e.arm_qpos_adr, e.arm_dof_adr)
    lim = np.abs(e.model.actuator_forcerange[e.arm_actuator_ids]).max(axis=1)
    v_max = np.asarray(e.robot.velocity_limits)
    n, period = physics_substeps(wm), float(wm["control_period"])
    weak = rng.random() < spec["weak_tracking_share"]
    wn = 4.0 if weak else float(spec["gains"]["wn"])
    kp, kd = wn ** 2, 2 * float(spec["gains"]["zeta"]) * wn
    frac = rng.uniform(*spec["weak_noise_fraction" if weak else "noise_fraction"])
    noise = OUNoise(rng, frac * lim, rng.uniform(*spec["noise_time"]), period)
    ref = MinJerkWaypoints(rng, home, e.joint_limits[:, 0], e.joint_limits[:, 1], np.asarray(spec["offsets"]),
                           v_max, float(spec["speed_fraction"]), float(spec["duration"]))
    grip = float(pp["gripper"]["open"])
    states, actions = [io.pack(e.data)], []
    v_cap = float(spec.get("speed_cap", 0.8)) * v_max
    for k in range(int(round(spec["duration"] / period))):
        q, qd = e.arm_qpos(), e.arm_qvel()
        qr, qdr, qddr = ref(e.time)
        # Speed governor: brake joints above speed_cap x their limit (part of the logged action).
        brake = -float(spec.get("speed_brake", 50.0)) * (qd - np.clip(qd, -v_cap, v_cap))
        tau = dyn.torque(q, qd, qddr + kp * (qr - q) + kd * (qdr - qd) + brake) + noise()
        tau = np.clip(tau, -lim, lim)
        if rng.random() < spec["gripper_switch_prob"]:
            grip = float(pp["gripper"]["close"] if grip == pp["gripper"]["open"] else pp["gripper"]["open"])
        e.set_arm_command(tau)
        e.set_gripper(grip)
        e.step(n)
        s = io.pack(e.data)
        if not np.all(np.isfinite(s)) or np.any(np.abs(s[7:14]) > 2.0 * v_max):
            break  # stop before a runaway state enters the data
        actions.append(normalize_action(tau, lim, grip))
        states.append(s)
    return {"states": np.array(states), "actions": np.array(actions).reshape(-1, ACTION_DIM),
            "kind": "explore", "case": case, "noise_fraction": float(frac), "weak": bool(weak)}


class HeldNoisyTorque(Controller):
    """Wraps a torque controller: its output at each model-step boundary, plus OU noise, is held for
    the whole step. The inner observer is told the torque actually applied. The noise is scaled by
    the reference speed (full at >= moving_speed rad/s), so it acts during motions and fades out when
    the supervisor waits for the arm to come to rest."""

    def __init__(self, inner, n: int, noise: OUNoise, lim: np.ndarray, moving_speed: float = 0.2):
        self.inner, self.n, self.noise, self.lim = inner, n, noise, lim
        self.moving_speed = moving_speed
        self.k, self.held, self.log = 0, None, []
        self.using_fallback = False

    def reset(self) -> None:
        self.inner.reset()
        self.k, self.held = 0, None

    def compute(self, q, qd, q_ref, qd_ref, dt, t=None, qdd_ref=None):
        out = np.asarray(self.inner.compute(q, qd, q_ref, qd_ref, dt, t=t, qdd_ref=qdd_ref), float)
        self.using_fallback = bool(getattr(self.inner, "using_fallback", False))
        if self.k % self.n == 0:
            gate = min(1.0, float(np.max(np.abs(qd_ref))) / self.moving_speed)
            self.held = np.clip(out + gate * self.noise(), -self.lim, self.lim)
            self.log.append(self.held.copy())
        self.k += 1
        obs = getattr(self.inner, "observer", None)
        if obs is not None:
            obs.applied(self.held)
        return self.held.copy()


def run_pick_place(wm: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    spec = wm["collect"]["pick_place"]
    cfg = copy.deepcopy(wm["base"])
    cfg["controller"]["type"] = "torque_mpc"
    obs = cfg["controller"]["torque_mpc"].setdefault("disturbance_observer", {})
    obs["enabled"], obs["feedthrough"] = True, False  # torque constant over each 20 ms step
    case = sample_case(rng, spec, f"pick_place_{seed}")
    ep = PickPlaceEpisode(cfg, case)
    e, n = ep.engine, physics_substeps(wm)
    lim = np.abs(e.model.actuator_forcerange[e.arm_actuator_ids]).max(axis=1)
    frac = rng.uniform(*spec["noise_fraction"])
    wrapper = HeldNoisyTorque(ep.controller, n, OUNoise(rng, frac * lim, rng.uniform(*spec["noise_time"]),
                                                       float(wm["control_period"])), lim)
    ep.controller = wrapper
    io = StateIO.from_engine(e)
    states, grips = [], []
    # Gripper requests of the supervisor take effect at the next model-step boundary (<= 18 ms later),
    # so the gripper command is constant within every logged step.
    grip = {"requested": float(e.data.ctrl[e.gripper_actuator_id]), "applied": float(e.data.ctrl[e.gripper_actuator_id])}
    set_gripper = e.set_gripper
    e.set_gripper = lambda value: grip.__setitem__("requested", float(value))

    def before(episode):
        if episode.steps % n == 0:  # model-step boundary: record the state, latch the gripper command
            states.append(io.pack(e.data))
            grip["applied"] = grip["requested"]
            grips.append(grip["applied"])
        set_gripper(grip["applied"])

    ep.before_step = before
    ep.start()
    while ep.advance():
        pass
    result = ep.finish()
    taus = wrapper.log
    if ep.steps % n == 0:
        states.append(io.pack(e.data))
    else:  # last model step incomplete: drop it
        taus, grips = taus[:-1], grips[:-1]
        states = states[:len(taus) + 1]
    actions = np.array([normalize_action(t, lim, g) for t, g in zip(taus, grips)]).reshape(-1, ACTION_DIM)
    return {"states": np.array(states).reshape(-1, STATE_DIM), "actions": actions, "kind": "pick_place",
            "case": case, "noise_fraction": float(frac), "success": bool(result["success"]),
            "failure_stage": result.get("failure_stage")}


def _job(args):
    kind, seed, wm = args
    t = time.perf_counter()
    try:
        out = (run_explore if kind == "explore" else run_pick_place)(wm, seed)
    except Exception as exc:  # recorded, not hidden: the summary counts failed collections
        return {"kind": kind, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    out["seed"], out["wall_s"] = seed, time.perf_counter() - t
    return out


def save_dataset(path: Path, episodes: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    states = np.concatenate([ep["states"] for ep in episodes]).astype(np.float32)
    actions = np.concatenate([ep["actions"] for ep in episodes]).astype(np.float32)
    s_off = np.cumsum([0] + [len(ep["states"]) for ep in episodes])
    a_off = np.cumsum([0] + [len(ep["actions"]) for ep in episodes])
    info = [{k: v for k, v in ep.items() if k not in ("states", "actions")} for ep in episodes]
    np.savez_compressed(path, states=states, actions=actions, state_offsets=s_off, action_offsets=a_off,
                        info=json.dumps(info), meta=json.dumps(meta))


def load_dataset(path: str | Path) -> dict:
    """-> {"episodes": [{"states", "actions", **info}], "meta": {...}}."""
    with np.load(path, allow_pickle=False) as z:  # z[key] decompresses on every access: read each array once
        info, meta = json.loads(str(z["info"])), json.loads(str(z["meta"]))
        so, ao, states, actions = z["state_offsets"], z["action_offsets"], z["states"], z["actions"]
    eps = [{**info[i], "states": states[so[i]:so[i + 1]], "actions": actions[ao[i]:ao[i + 1]]}
           for i in range(len(info))]
    return {"episodes": eps, "meta": meta}


def write_sample(src: str | Path, dst: str | Path, explore: int = 2, pick_place: int = 2, explore_steps: int = 200) -> None:
    """Small committed sample for the tests: the first `explore` exploration episodes (truncated) and the
    first `pick_place` pick-and-place episodes (whole, at least one successful)."""
    ds = load_dataset(src)
    ex = [e for e in ds["episodes"] if e["kind"] == "explore"][:explore]
    pps = [e for e in ds["episodes"] if e["kind"] == "pick_place"]
    pp = sorted(pps, key=lambda e: not e["success"])[:1] + [e for e in pps if not e["success"]][:pick_place - 1]
    pp = (pp + [e for e in pps if all(e is not x for x in pp)])[:pick_place]
    ex = [{**e, "states": e["states"][:explore_steps + 1], "actions": e["actions"][:explore_steps]} for e in ex]
    save_dataset(Path(dst), ex + pp, {**ds["meta"], "sample_of": str(src), "collection_errors": []})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "world_model.yaml"))
    p.add_argument("--output")
    p.add_argument("--workers", type=int)
    p.add_argument("--explore", type=int, help="number of exploration episodes (default: config)")
    p.add_argument("--pick-place", type=int, help="number of pick-and-place episodes (default: config)")
    p.add_argument("--quick", action="store_true", help="tiny run for testing (6 + 2 episodes)")
    args = p.parse_args()
    wm = load_wm_config(args.config)
    c = wm["collect"]
    n_ex = args.explore if args.explore is not None else (6 if args.quick else c["explore"]["episodes"])
    n_pp = args.pick_place if args.pick_place is not None else (2 if args.quick else c["pick_place"]["episodes"])
    out = Path(args.output or c["output"])
    out = out if out.is_absolute() else ROOT / out
    ss = np.random.SeedSequence(int(c["seed"]))
    seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_ex + n_pp)]
    jobs = [("pick_place", s, wm) for s in seeds[n_ex:]] + [("explore", s, wm) for s in seeds[:n_ex]]
    workers = args.workers or int(c["workers"])
    t0 = time.perf_counter()
    episodes, errors = [], []
    with mp.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            (errors if "error" in r else episodes).append(r)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} episodes, {sum(len(e['actions']) for e in episodes)} transitions, "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
    episodes.sort(key=lambda r: (r["kind"], r["seed"]))
    pp = [e for e in episodes if e["kind"] == "pick_place"]
    meta = {"config": str(args.config), "control_period": wm["control_period"], "seed": c["seed"],
            "episodes": len(episodes), "transitions": int(sum(len(e["actions"]) for e in episodes)),
            "explore_episodes": len(episodes) - len(pp), "pick_place_episodes": len(pp),
            "pick_place_successes": int(sum(e["success"] for e in pp)), "collection_errors": errors,
            "wall_s": time.perf_counter() - t0}
    save_dataset(out, episodes, meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "collection_errors"}, indent=1))
    if errors:
        print(f"{len(errors)} episodes failed to collect, e.g. {errors[0]}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()

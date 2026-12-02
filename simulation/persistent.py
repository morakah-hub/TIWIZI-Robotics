"""Persistent, goal-conditioned pick-and-place episodes (v0.8 milestone 1).

One episode = one free box, one robot, one work-order book and one *observation window* of fixed
length (`horizon`, simulated seconds, identical for every method). The robot keeps watching the part
after its own placement; a scripted coworker may move the part; a supervisor decides whether to leave
the part alone or to pick it up again and place it where the current work order says.

Who knows what
--------------
* The supervisor (a `Policy`) sees only an `Observation` (the box pose, settledness of the box and the
  arm, the time) and the current `WorkOrder` (target position + tolerance), supplied separately. In this
  first version the box pose is MuJoCo ground truth and is labelled as such (`Observation.source`).
* The coworker (`Coworker`) is evaluator-side. Its schedule, the forces it applies, and what response is
  expected are never passed to the policy. It acts on the plant only, through `xfrc_applied` on the box
  (a force plus the torque of applying it low on the box, like a hand sliding it along the table).
  The arm controllers never see `xfrc_applied` (as in v0.4-v0.7).
* Scoring (`PersistentEpisode.score`) is evaluator-side: the final settled state at the end of the
  window, forbidden contacts over the whole episode, and per-attempt bookkeeping.

Physics
-------
Every robot action is an ordinary v0.6 pick-and-place job (`PickPlaceEpisode._pick_place`): planned from
the *current* arm reference, grasp computed from the *current* box pose, and the box moved only by
contact and friction. Nothing writes the box pose. A repair therefore starts from whatever state the arm,
gripper and box are actually in; constructing a fresh `PickPlaceEpisode` would reset the engine, so the
whole window is one persistent episode.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from simulation.manipulation import GRASP_PHASES, EpisodeFailure, PickPlaceEpisode
from tasks.pick_place import top_down_rotation


# ---------------------------------------------------------------------------------------------- orders


@dataclass
class WorkOrder:
    label: str                   # e.g. "A", "B"
    target: tuple[float, float]  # desired object-center (x, y) on the table, m
    tolerance: float             # m, 3-D distance of the settled object center from the target
    tilt_tolerance_deg: float
    issued_at: float = 0.0       # s (simulated)

    def target3d(self, z: float) -> np.ndarray:
        return np.array([self.target[0], self.target[1], z])


class OrderBook:
    """Work orders in force over time. The latest order issued at or before t is the current one.
    Orders may be issued while the episode runs (`issue`), e.g. a revision that arrives with a change."""

    def __init__(self, orders: list[WorkOrder]):
        self.orders = sorted(orders, key=lambda o: o.issued_at)

    def issue(self, order: WorkOrder) -> None:
        self.orders.append(order)
        self.orders.sort(key=lambda o: o.issued_at)

    def current(self, t: float) -> WorkOrder | None:
        cur = None
        for o in self.orders:
            if o.issued_at <= t + 1e-12:
                cur = o
        return cur


# ---------------------------------------------------------------------------------------------- observations


@dataclass
class Observation:
    t: float
    object_position: np.ndarray   # m, box center
    object_yaw: float             # rad, about world z (box symmetric: meaningful mod 90 deg)
    object_tilt_deg: float        # box z axis vs vertical
    object_settled: bool          # speed below the settle threshold for the settle time
    arm_at_rest: bool             # reference finished and joint speeds small
    source: str = "mujoco_ground_truth"


@dataclass
class Decision:
    kind: str                     # "wait" | "leave" | "pick_place"
    reason: str
    target: tuple[float, float] | None = None
    order: str | None = None


def goal_distance(obs: Observation, order: WorkOrder, z: float) -> float:
    return float(np.linalg.norm(obs.object_position - order.target3d(z)))


def goal_satisfied(obs: Observation, order: WorkOrder, z: float) -> bool:
    return goal_distance(obs, order, z) <= order.tolerance and obs.object_tilt_deg <= order.tilt_tolerance_deg


# ---------------------------------------------------------------------------------------------- policies


class Policy:
    """A supervisor's decision rule. `decide` is called only when the box is settled, the arm is at rest
    and a work order is in force; it sees the observation and the order, nothing else."""

    name = "policy"

    def __init__(self, z_rest: float, params: dict | None = None):
        self.z = z_rest              # object-center height when resting on the table (geometry, known)
        self.params = params or {}

    def decide(self, obs: Observation, order: WorkOrder) -> Decision:
        raise NotImplementedError

    def job_finished(self, decision: Decision, success: bool, obs_after: Observation | None) -> None:
        pass


class OnePassPolicy(Policy):
    """The v0.6 behavior: execute the first work order once, then only watch (passive window)."""

    name = "one_pass"

    def __init__(self, z_rest, params=None):
        super().__init__(z_rest, params)
        self.done = False

    def decide(self, obs, order):
        if not self.done:
            return Decision("pick_place", f"execute order {order.label}", tuple(order.target), order.label)
        return Decision("wait", "one pass done; watching only")

    def job_finished(self, decision, success, obs_after):
        self.done = True


class RepeatOnChangePolicy(Policy):
    """One pass, then repeat the last placement whenever the part moved more than `change_threshold`
    since the robot's own last successful placement. It does not consult the work order again."""

    name = "repeat_on_change"

    def __init__(self, z_rest, params=None):
        super().__init__(z_rest, params)
        self.last: Decision | None = None
        self.reference: np.ndarray | None = None
        self.pending_reference = False
        self.threshold = float(self.params.get("change_threshold", 0.002))

    def decide(self, obs, order):
        if self.last is None:
            return Decision("pick_place", f"execute order {order.label}", tuple(order.target), order.label)
        if self.pending_reference:  # first settled observation after the robot's own placement
            self.reference, self.pending_reference = obs.object_position.copy(), False
        if self.reference is None:  # the last placement failed: keep repeating it (bounded by the episode)
            return Decision("pick_place", "last placement failed: repeat it", self.last.target, self.last.order)
        moved = float(np.linalg.norm(obs.object_position[:2] - self.reference[:2]))
        if moved > self.threshold:
            return Decision("pick_place", f"part moved {1e3 * moved:.1f} mm since my placement: repeat it",
                            self.last.target, self.last.order)
        return Decision("wait", f"part where I left it ({1e3 * moved:.1f} mm)")

    def job_finished(self, decision, success, obs_after):
        self.last = decision
        self.reference = None
        self.pending_reference = success


class GoalAwarePolicy(Policy):
    """Compare the observed part with the *current* work order: leave it if the order is satisfied
    (whoever put it there), otherwise pick it up from where it is and place it at the order's target."""

    name = "goal_aware"

    def decide(self, obs, order):
        d = goal_distance(obs, order, self.z)
        if goal_satisfied(obs, order, self.z):
            return Decision("leave", f"order {order.label} satisfied ({1e3 * d:.1f} mm <= {1e3 * order.tolerance:.0f} mm)",
                            order=order.label)
        why = (f"part {1e3 * d:.1f} mm from order {order.label} target" if d > order.tolerance
               else f"part tilted {obs.object_tilt_deg:.1f} deg")
        return Decision("pick_place", why, tuple(order.target), order.label)


POLICIES = {p.name: p for p in (OnePassPolicy, RepeatOnChangePolicy, GoalAwarePolicy)}


# ---------------------------------------------------------------------------------------------- coworker


class Coworker:
    """Evaluator-side scripted actor that moves the box with external forces (never seen by the robot).

    Actions (dicts, from the config):
      {kind: push,  force: [fx, fy], duration: s, height: m,       one lateral push, then let go; profile
       profile: constant | half_sine}                             half_sine = F sin(pi t / T): the force fades
                                                                   while the box slows, so it does not tip
      {kind: slide, to: [x, y], duration: s, hold: s}             a hand holds the box upright and slides it
                                                                   along a minimum-jerk path (force <= 7 N
                                                                   plus an uprighting torque), then lets go
      trigger: {at: s} | {after_job: k, delay: s}                   absolute time, or after the robot's
                                                                   k-th job ended and the arm is at rest
      issue_order: {label, target}  (optional)                     a work-order revision issued when the
                                                                   coworker lets go (supplied to the robot
                                                                   through the order book only)
    Tipping physics of this 50 x 50 x 60 mm box with friction 1: friction alone decelerates it at ~g, more
    than g * half-width / center height = 8.2 m/s^2, so a fast *free* slide tips it forward when it stops;
    a hard push low on the box (> ~8.6 N at 5 mm) tips it backward. Pushes therefore act 5 mm above the
    table (`height`, lever-arm torque added) with a fading half-sine force, and larger moves are slides by
    a holding hand. Every applied force is recorded."""

    def __init__(self, actions: list[dict], orders: OrderBook | None = None, tolerance: float = 0.01,
                 tilt_tolerance_deg: float = 10.0, record_every: int = 5):
        self.actions = [dict(a) for a in actions]
        self.orders = orders
        self.tol, self.tilt_tol = tolerance, tilt_tolerance_deg
        self.record_every = record_every
        self.log: list[dict] = []
        self._active: dict | None = None
        self._queue = list(range(len(self.actions)))
        self._settle_watch: dict | None = None

    # -- triggers
    def _due(self, a: dict, ep: "PersistentEpisode") -> bool:
        tr = a.get("trigger") or {}
        t = ep.engine.time
        if "at" in tr:
            return t >= float(tr["at"])
        if "after_job" in tr:
            k = int(tr["after_job"])
            if len(ep.jobs) <= k or ep.jobs[k].get("t_end") is None or ep.executing:
                return False
            return t >= ep.jobs[k]["t_end"] + float(tr.get("delay", 1.0))
        raise ValueError(f"coworker trigger {tr}")

    def __call__(self, ep: "PersistentEpisode") -> None:
        d, m = ep.engine.data, ep.engine.model
        b = ep.obj_body
        if self._active is None and self._queue and self._settle_watch is None:
            a = self.actions[self._queue[0]]
            if self._due(a, ep):
                self._queue.pop(0)
                self._start(a, ep)
        if self._active is not None:
            self._apply(ep)
        else:
            d.xfrc_applied[b] = 0.0
        if self._settle_watch is not None:
            self._watch_settle(ep)

    def _start(self, a: dict, ep: "PersistentEpisode") -> None:
        p, _ = ep.object_pose()
        entry = {"kind": a["kind"], "t_start": float(ep.engine.time), "object_start": p.tolist(),
                 "arm_object_clearance_mm": 1e3 * ep.arm_object_clearance(), "robot_executing": ep.executing,
                 "wrench": []}
        if a["kind"] == "slide":
            to = np.array([*a["to"], p[2]])
            entry["slide_to"] = to.tolist()
            _, R0 = ep.object_pose()
            self._ref = (p.copy(), to, float(a["duration"]), R0)
        _, R = ep.object_pose()
        entry["tilt_start_deg"] = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        self.log.append(entry)
        self._active = {"a": a, "t0": float(ep.engine.time), "entry": entry}

    def _apply(self, ep: "PersistentEpisode") -> None:
        d = ep.engine.data
        b = ep.obj_body
        act = self._active
        a, t = act["a"], ep.engine.time - act["t0"]
        p, R = ep.object_pose()
        jnt = ep.engine.model.body_jntadr[b]
        dof = ep.engine.model.jnt_dofadr[jnt]
        vel = d.qvel[dof:dof + 3].copy()
        if a["kind"] == "push":
            T = float(a["duration"])
            if t >= T:
                return self._end(ep)
            shape = 1.0 if a.get("profile", "constant") == "constant" else float(np.sin(np.pi * t / T))
            f = shape * np.array([*a["force"], 0.0], float)
        elif a["kind"] == "slide":
            p0, p1, T, R0 = self._ref
            if t >= T + float(a.get("hold", 0.4)):
                return self._end(ep)
            tau = min(t / T, 1.0)
            s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
            sd = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / T if t < T else 0.0
            pr, vr = p0 + s * (p1 - p0), sd * (p1 - p0)
            kp, kd = float(a.get("kp", 2000.0)), float(a.get("kd", 60.0))
            f = kp * (pr - p) + kd * (vr - vel)
            n = np.linalg.norm(vr[:2])
            if n > 1e-6:  # friction feed-forward (the coworker feels the box's friction)
                mass = float(ep.engine.model.body_mass[b])
                f[:2] += float(a.get("friction_ff", 1.0)) * mass * 9.81 * vr[:2] / n
            f[2] = 0.0
            cap = float(a.get("max_force", 7.0))
            nf = np.linalg.norm(f)
            if nf > cap:
                f *= cap / nf
            # The coworker's hand holds the box upright while sliding it (orientation PD toward its start pose;
            # the free joint's angular velocity is in the body frame).
            E = R0.T @ R - R.T @ R0
            e = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
            w = d.qvel[dof + 3:dof + 6]
            torque = -float(a.get("k_rot", 2.0)) * (R @ e) - float(a.get("d_rot", 0.05)) * (R @ w)
        else:
            raise ValueError(a["kind"])
        if a["kind"] == "push":  # force applied `height` above the table: add the lever-arm torque about the COM
            lever = np.array([0.0, 0.0, -(ep.obj_half[2] - float(a.get("height", 0.005)))])
            torque = np.cross(lever, f)
        d.xfrc_applied[b, :3] = f
        d.xfrc_applied[b, 3:] = torque
        if ep.steps % self.record_every == 0:
            act["entry"]["wrench"].append([round(float(ep.engine.time), 4), *[round(float(x), 4) for x in f[:2]]])

    def _end(self, ep: "PersistentEpisode") -> None:
        ep.engine.data.xfrc_applied[ep.obj_body] = 0.0
        entry = self._active["entry"]
        entry["t_end"] = float(ep.engine.time)
        a = self._active["a"]
        if "issue_order" in a and self.orders is not None:  # the revision arrives when the coworker lets go
            o = a["issue_order"]
            order = WorkOrder(o["label"], tuple(o["target"]), self.tol, self.tilt_tol, float(ep.engine.time))
            self.orders.issue(order)
            entry["issued_order"] = asdict(order)
        self._active = None
        self._settle_watch = {"entry": entry, "since": None}

    def _watch_settle(self, ep: "PersistentEpisode") -> None:
        w = self._settle_watch
        v, om = ep.object_speed()
        cr = ep.criteria
        if v < cr.settle_speed and om < 0.05:
            w["since"] = ep.engine.time if w["since"] is None else w["since"]
            if ep.engine.time - w["since"] >= cr.settle_time:
                p, _ = ep.object_pose()
                e = w["entry"]
                e["t_settled"] = float(ep.engine.time)
                e["object_settled"] = p.tolist()
                e["displacement_mm"] = 1e3 * float(np.linalg.norm(np.array(p) - np.array(e["object_start"])))
                e["order_after"] = self._order_state(ep, p)
                # Judge the change against the order in force after it (an order may be revised with the move).
                e["order_before"] = self._order_state(ep, e["object_start"], tilt_deg=e.get("tilt_start_deg"))
                e["effect"] = self._classify(e["order_before"], e["order_after"])
                self._settle_watch = None
        else:
            w["since"] = None

    def _order_state(self, ep: "PersistentEpisode", p, tilt_deg: float | None = None) -> dict | None:
        if not self.orders or not self.orders.orders:
            return None
        # The order in force, or (before the first order arrives) the first order the robot will receive.
        order = self.orders.current(ep.engine.time) or self.orders.orders[0]
        if tilt_deg is None:
            _, R = ep.object_pose()
            tilt_deg = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
        tilt = tilt_deg
        dist = float(np.linalg.norm(np.asarray(p) - order.target3d(ep.z_rest)))
        return {"order": order.label, "distance_mm": 1e3 * dist,
                "satisfied": bool(dist <= order.tolerance and tilt <= order.tilt_tolerance_deg)}

    @staticmethod
    def _classify(before, after) -> str:
        if after is None:
            return "unknown"
        if before is not None and before["satisfied"] and not after["satisfied"]:
            return "harmful"
        if after["satisfied"] and (before is None or not before["satisfied"]):
            return "helpful"
        if after["satisfied"]:
            return "acceptable"
        return "neutral_unsatisfied"


# ---------------------------------------------------------------------------------------------- episode


@dataclass
class PersistentSettings:
    horizon: float = 40.0         # s: the observation window ends here for every method
    max_jobs: int = 3             # pick-and-place attempts per episode (initial + repairs + retries)
    min_job_time: float = 13.0    # s: no new attempt that could not finish inside the window
    stable_window: float = 1.0    # s: the goal must hold over the last part of the window
    record_every: int = 5         # physics steps between trace samples

    @classmethod
    def from_config(cls, cfg: dict | None) -> "PersistentSettings":
        cfg = dict(cfg or {})
        return cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})


class PersistentEpisode(PickPlaceEpisode):
    """A pick-and-place episode that stays alive for a fixed window and is driven by a `Policy`."""

    def __init__(self, cfg: dict, case: dict, policy: Policy, orders: OrderBook, coworker: Coworker | None = None,
                 settings: PersistentSettings | None = None, on_decision=None, hash_until=None):
        self.settings = settings or PersistentSettings()
        super().__init__(cfg, case, record_every=self.settings.record_every)
        self.policy, self.orders, self.coworker = policy, orders, coworker
        self.z_rest = float(self.pp["table_height"] + self.obj_half[2])
        self.horizon = float(self.settings.horizon)
        self.jobs: list[dict] = []
        self.decisions: list[dict] = []
        self.executing = False
        self.unrecoverable: str | None = None
        self.grasp_phases = GRASP_PHASES | {"recover_release"}
        if coworker is not None:
            self.before_step = coworker  # evaluator-side hook; the policy never sees it
        self._quiet_since = None
        self._last_logged: tuple | None = None
        self._obs_hash = hashlib.sha256()
        self._hash_frozen = None
        self.on_decision = on_decision

    # -- measurements available to the supervisor
    def observe(self) -> Observation:
        p, R = self.object_pose()
        v, om = self.object_speed()
        cr = self.criteria
        t = float(self.engine.time)
        if v < cr.settle_speed and om < 0.05:
            self._quiet_since = t if self._quiet_since is None else self._quiet_since
        else:
            self._quiet_since = None
        settled = self._quiet_since is not None and t - self._quiet_since >= cr.settle_time
        rest = self.ref.finished(t) and float(np.abs(self.engine.arm_qvel()).max()) < 0.02
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        return Observation(t, p, yaw, tilt, settled, rest)

    def arm_object_clearance(self, cap: float = 0.5) -> float:
        m, d = self.engine.model, self.engine.data
        best = cap
        for a in self._robot_geoms:
            best = min(best, mujoco.mj_geomDistance(m, d, a, self.obj_geom, min(best, cap), None))
        return float(best)

    def _step(self) -> None:
        super()._step()
        if self._hash_frozen is None:  # running digest of everything the supervisor could observe
            d = self.engine.data
            self._obs_hash.update(np.round(d.qpos, 12).tobytes())
            self._obs_hash.update(np.round(d.qvel, 9).tobytes())

    def observation_digest(self) -> str:
        return self._hash_frozen or self._obs_hash.hexdigest()

    # -- the supervisor loop
    def _enter(self, phase: str) -> None:
        super()._enter(phase)
        self.phase_log[-1]["job"] = len(self.jobs) - 1 if self.executing else None

    def _program(self):
        s = self.settings
        self._enter("observe")
        while self.engine.time < self.horizon - 1e-9:
            obs = self.observe()
            order = self.orders.current(obs.t)
            if order is not None and obs.object_settled and obs.arm_at_rest and self.unrecoverable is None:
                dec = self.policy.decide(obs, order)
                if dec.kind == "pick_place":
                    refusal = None
                    if len(self.jobs) >= s.max_jobs:
                        refusal = f"attempt budget exhausted ({s.max_jobs} attempts)"
                    elif self.horizon - obs.t < s.min_job_time:
                        refusal = f"only {self.horizon - obs.t:.1f} s left in the window (< {s.min_job_time:.0f} s per attempt)"
                    if refusal is not None:
                        dec = Decision("refused", f"wanted to act ({dec.reason}) but {refusal}", dec.target, dec.order)
                self._log_decision(dec, obs, order)
                if dec.kind == "pick_place":
                    yield from self._run_job(dec, order, obs)
                    self._enter("observe")
                    self._quiet_since = None
                    self._last_logged = None
                    continue
            yield
        self._enter("end")

    def _log_decision(self, dec: Decision, obs: Observation, order: WorkOrder) -> None:
        d = goal_distance(obs, order, self.z_rest)
        key = (dec.kind, dec.order, order.label, round(1e3 * d))
        if key == self._last_logged:
            return
        self._last_logged = key
        entry = {"t": obs.t, "policy": self.policy.name, "decision": dec.kind, "reason": dec.reason,
                 "order": order.label, "observed_object": obs.object_position.tolist(),
                 "observed_distance_mm": 1e3 * d, "observation_source": obs.source}
        self.decisions.append(entry)
        if self.on_decision is not None:
            self.on_decision(self, entry)

    def _grasp_yaw(self, obs: Observation) -> float:
        """Top-down grasp across a pair of box faces: the box yaw folded into [-45, 45) deg."""
        y = (obs.object_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return float(y)

    def _run_job(self, dec: Decision, order: WorkOrder, obs: Observation):
        job = {"index": len(self.jobs), "t_start": float(self.engine.time), "reason": dec.reason,
               "order": dec.order, "target": list(dec.target), "object_start": obs.object_position.tolist(),
               # evaluator-side bookkeeping (ground truth at the start of the attempt):
               "goal_satisfied_at_start": goal_satisfied(obs, order, self.z_rest)}
        self.jobs.append(job)
        self.executing = True
        self.metrics = {}
        ok = False
        try:
            yield from self._job_body(dec, order, obs, job)
            job.update(outcome="success")
            ok = True
        except EpisodeFailure as exc:
            job.update(outcome="failed", failure_stage=exc.stage, failure_reason=exc.reason)
            yield from self._recover(job)
        job["metrics"] = dict(self.metrics)
        job["t_end"] = float(self.engine.time)
        self.executing = False
        self.policy.job_finished(dec, ok, None)

    def _job_body(self, dec: Decision, order: WorkOrder, obs: Observation, job: dict):
        """The robot action of one attempt: the ordinary pick-and-place from the current state."""
        job["method"] = "ordinary"
        yield from self._pick_place(dec.target, self._grasp_yaw(obs))

    def _recover(self, job: dict):
        """After a failed attempt: open the gripper, wait for the fingers, back off 100 mm straight up."""
        pp = self.pp
        try:
            self._enter("recover_release")
            self.engine.set_gripper(pp["gripper"]["open"])
            state = {"last": self.finger_width(), "n": 0}

            def stopped():
                w = self.finger_width()
                state["n"] = state["n"] + 1 if abs(w - state["last"]) < 2e-6 else 0
                state["last"] = w
                return state["n"] >= 25
            yield from self._wait(stopped, float(pp["timeouts"]["release"]), "fingers did not come to rest")
            self._enter("recover_retreat")
            q = self.ref.reference(self.engine.time).q
            p, R = self.kin.fk_pose(q)
            if p[2] < self.z_rest + 0.25:
                yaw = float(np.arctan2(R[1, 1], R[0, 1]))  # finger axis = site y
                yield from self._execute(self._line(p + [0, 0, 0.10], top_down_rotation(yaw),
                                                    float(pp["timing"]["line_time"]), "near_object"))
            job["recovery"] = "ok"
        except EpisodeFailure as exc:
            job["recovery"] = f"failed at {exc.stage}: {exc.reason}"
            self.unrecoverable = job["recovery"]

    # -- evaluation
    def finish(self) -> dict:
        res = super().finish()
        res.update(self.score())
        return res

    def score(self) -> dict:
        s = self.settings
        order = self.orders.current(self.engine.time)
        p, R = self.object_pose()
        v, om = self.object_speed()
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        dist = float(np.linalg.norm(p - order.target3d(self.z_rest)))
        settled = v < self.criteria.settle_speed and om < 0.05
        met_now = dist <= order.tolerance and tilt <= order.tilt_tolerance_deg
        # Stable: the goal held at every trace sample of the last `stable_window` seconds.
        t_end = float(self.engine.time)
        held = all(float(np.linalg.norm(np.asarray(tr["object"]) - order.target3d(self.z_rest))) <= order.tolerance
                   for tr in self.trace if tr["t"] >= t_end - s.stable_window)
        stable = bool(met_now and settled and held)
        # Time the goal became (and stayed) satisfied, from the trace.
        t_done = None
        for tr in self.trace:
            ok = float(np.linalg.norm(np.asarray(tr["object"]) - order.target3d(self.z_rest))) <= order.tolerance
            if ok and t_done is None:
                t_done = tr["t"]
            elif not ok:
                t_done = None
        cw = self.coworker.log if self.coworker else []
        harmful = [e for e in cw if e.get("effect") == "harmful"]
        unnecessary = sum(1 for j in self.jobs if j["goal_satisfied_at_start"])
        robot_busy = sum((j.get("t_end") or t_end) - j["t_start"] for j in self.jobs)
        return {
            "method": self.policy.name, "horizon_s": self.horizon,
            "final_order": order.label, "final_target": list(order.target),
            "final_object": p.tolist(), "final_distance_mm": 1e3 * dist, "final_tilt_deg": tilt,
            "final_settled": bool(settled), "stable_goal_completion": stable,
            "goal_satisfied_since_s": t_done if stable else None,
            "harmful_changes": len(harmful),
            "harmful_left_uncorrected": int(bool(harmful) and not stable),
            "pick_attempts": len(self.jobs), "unnecessary_pick_attempts": unnecessary,
            "failed_attempts": sum(1 for j in self.jobs if j.get("outcome") == "failed"),
            "robot_busy_sim_s": robot_busy, "unrecoverable": self.unrecoverable,
            "jobs": self.jobs, "decisions": self.decisions, "coworker": cw,
            "observation_source": "mujoco_ground_truth",
        }

    def freeze_digest(self) -> None:
        self._hash_frozen = self._obs_hash.hexdigest()


# ---------------------------------------------------------------------------------------------- + saved recipe


def _recipe_episode_class():
    from simulation.skills import SlideSkills  # local import: skills imports this module's neighbours only

    class RecipeRecoveryEpisode(SlideSkills, PersistentEpisode):
        """PersistentEpisode in a scene with a fixture, with a saved slide recipe as a fallback (v0.8 M2 -> M1).

        For each attempt the supervisor first checks, without moving, whether the ordinary grasp can be planned
        from the current state (box-aligned yaws 0 and 90 deg, the same planner and checker as execution). If it
        can, it runs the ordinary job at that yaw. If neither yaw plans and a recipe is loaded, it executes the
        recipe from the current state (its slides, re-observing the box after each, then the grasp at the
        recipe's yaw) and the job ends with the usual placement verification."""

        def __init__(self, cfg, case, policy, orders, coworker=None, settings=None, recipe=None, **kw):
            super().__init__(cfg, case, policy, orders, coworker, settings, **kw)
            self._init_slides(cfg["skills"])
            self.recipe = recipe

        def goal_xy(self):
            o = self.orders.current(self.engine.time)
            return np.asarray(o.target if o else self.case["place"], float)

        def _job_body(self, dec, order, obs, job):
            yaw_rel, checks = self.best_grasp_yaw([0.0, 90.0])
            job["ordinary_grasp_check"] = [{k: c.get(k) for k in ("yaw_rel_deg", "feasible", "stage", "kind", "reason",
                                                                  "clearance_to_fixture_mm")} for c in checks]
            st = self.box_state()
            if yaw_rel is not None:
                job["method"] = "ordinary"
                yield from self._pick_place(dec.target, np.radians(st["yaw_deg"] + yaw_rel))
                return
            if self.recipe is None:
                job["method"] = "ordinary (planning check failed; no recipe)"
                raise EpisodeFailure("plan", f"ordinary grasp cannot be planned: {checks[0].get('reason')}")
            job["method"] = "recipe"
            job["recipe"] = self.recipe
            for k, a in enumerate(self.recipe["slides"]):
                yield from self._slide(k, a)
            st = self.box_state()
            yield from self._pick_place(dec.target, np.radians(st["yaw_deg"] + float(self.recipe["grasp_yaw_rel_deg"])))
            job["slides"] = self.slide_log[-len(self.recipe["slides"]):] if self.recipe["slides"] else []

    return RecipeRecoveryEpisode

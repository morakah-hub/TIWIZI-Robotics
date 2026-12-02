"""Manipulation skill discovery (v0.8 milestone 2): primitives, fixture frame, rollouts and recipes.

The physical challenge is a free box next to a short fixed rail (environments/pick_place_rail.xml). The
ordinary v0.6 grasp is top-down: the open fingers straddle the box 40 mm from its center and must keep the
project-wide 20 mm planning clearance to every fixture. Close to the rail that clearance cannot be met at
any grasp angle. A search (skill_discovery.py) composes the building blocks below, executes every
candidate in MuJoCo with the ordinary controller, planner, collision checker and contact monitor, scores
the measured outcome, and saves the best sequence as a small JSON recipe.

Building blocks (all executed by physics; nothing writes the box pose)
------------------------------------------------------------------------
* `slide`: close the gripper to a 12 mm gap, go above a standoff point next to one box face, descend beside the face,
  push straight into it for a finite distance with the closed fingertips (deliberate fingertip-box
  contact), back off, lift, open the gripper, and wait for the box to settle (re-observed).
* `grasp`: the v0.6 pick-and-place job (`PickPlaceEpisode._pick_place`) at a chosen yaw relative to the
  box, from the current measured state, to the goal position.

Fixture frame (how recipes are written)
---------------------------------------
Origin at the rail center on the table. `v` = horizontal unit normal of the rail pointing from the rail
toward the box center (so the box is always on the +v side). `u` = unit vector along the rail pointing
toward the rail end nearer to the box center (the box is always at u >= 0; if it is within 1 mm of the
middle, u = the rail's local +x). z = up. Mirroring the layout (box on the other side of the rail, or near
the other end) flips v or u in the world, so the same recipe applies on either side.

* A slide names a box face by the fixture direction its outward normal is closest to: "+u", "-u", "+v",
  "-v" ("-v" faces the rail). The fingertips push *into* that face (box motion along -normal).
* `contact_offset` (m): along the face, measured along +v for the u faces and along +u for the v faces,
  from the face center. `distance` (m): how far the fingertips travel past the face's initial position.
  `hand`: "along_face" (finger axis along the face; the side of the nearly closed fingers pushes) or
  "across_face" (finger axis along the push; the outer side of the leading finger pushes). `height` (m,
  optional): end-effector height above the table while pushing (fingertips 8.9 mm lower).
* `contact: far_edge` (v0.8, the one maneuver added from the failure logs): on a u face, the contact point is
  the face edge farthest from the rail (offset = face half-width - `edge_margin`) instead of a free offset.
* Grasp yaw: degrees relative to the box's own yaw (0 = the v0.6 grasp across the box's x faces).

Collision rules added for the slide (planning/collision.py exceptions; every other pair keeps 20 mm):
  slide_near  descending beside / backing off the face: hand+fingers vs box >= 5 mm, fingers vs table >= 5 mm
  slide_release backing off the face: fingers vs box any (they start in contact), hand vs box >= 0 (the
              box may lean on the fingers at the end of a push; moving away only increases the distance)
  slide_push  pushing: fingers vs box any (intended contact), hand vs box >= 5 mm, the box attached to the
              hand in the planner's model (its predicted sweep), box vs table >= -2 mm (it slides on the
              table), box vs fixture >= `object_fixture_min`, fingers vs table >= 5 mm
The plant monitor allows finger-box contact only in the phases "slide_push" and "slide_backoff" (and the
v0.6 grasp phases). Hand-box contact is forbidden in every phase. Note: while the box is attached in the
planner's model it counts as a robot part there, so hand-box distance is checked as self-collision
(penetration only); the push height must keep the hand above the box top (see configs/skills.yaml).
Robot-table, robot-fixture, hand-box and box-fixture contacts stay forbidden in every phase.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from simulation.manipulation import GRASP_PHASES, EpisodeFailure, PickPlaceEpisode
from tasks.pick_place import CartesianSegment, PathInfeasible, top_down_rotation

FACES = ("+u", "-u", "+v", "-v")


def yaw_quat(yaw: float) -> list[float]:
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]


def wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------------------------------------- setups


@dataclass
class Setup:
    """One physical challenge: rail pose, box pose, goal position (all world, table plane)."""

    name: str
    rail_center: tuple[float, float]
    rail_yaw_deg: float
    box_center: tuple[float, float]
    box_yaw_deg: float
    goal: tuple[float, float]
    seed: int = 0
    mass: float = 0.4
    gap_mm: float | None = None          # nearest box-rail distance (bookkeeping)
    along_mm: float | None = None        # box offset along the rail (bookkeeping)
    side: int = 1                        # +1 / -1: which side of the rail (bookkeeping)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def relative(cls, name: str, rail_center, rail_yaw_deg: float, gap: float, along: float, goal,
                 box_yaw_rel_deg: float = 0.0, side: int = 1, seed: int = 0, rail_half=(0.06, 0.01),
                 box_half: float = 0.025, tags=None) -> "Setup":
        """Place the box `gap` (m) from the rail's long face, `along` (m) from its middle, on `side`."""
        th = np.radians(rail_yaw_deg)
        u = np.array([np.cos(th), np.sin(th)])
        v = side * np.array([-np.sin(th), np.cos(th)])
        rel = np.radians(box_yaw_rel_deg)
        ext = box_half * (abs(np.cos(rel)) + abs(np.sin(rel)))  # box half-extent along v
        c = np.asarray(rail_center, float) + u * along + v * (rail_half[1] + gap + ext)
        return cls(name, tuple(map(float, rail_center)), float(rail_yaw_deg), (float(c[0]), float(c[1])),
                   wrap_deg(rail_yaw_deg + box_yaw_rel_deg), tuple(map(float, goal)), int(seed),
                   gap_mm=1e3 * gap, along_mm=1e3 * along, side=side, tags=list(tags or []))

    def case(self, pp: dict) -> dict:
        hz = pp["object"]["half_size"][2]
        z = pp["table_height"]
        return {"name": self.name, "object": list(self.box_center), "place": list(self.goal), "seed": self.seed,
                "mass": self.mass,
                "extra_overrides": {"bodies": {
                    "fixture": {"pos": [*self.rail_center, z], "quat": yaw_quat(np.radians(self.rail_yaw_deg))},
                    pp["object"]["body"]: {"pos": [*self.box_center, z + hz],
                                           "quat": yaw_quat(np.radians(self.box_yaw_deg))}}}}


# ---------------------------------------------------------------------------------------------- episode


class SlideSkills:
    """Mixin for a PickPlaceEpisode subclass: fixture frame, the slide primitive, static grasp checks.
    Call `_init_slides(cfg["skills"])` after PickPlaceEpisode.__init__. Used by SkillEpisode (discovery
    rollouts) and by simulation/persistent.py's RecipeRecoveryEpisode (milestone 1 + the saved recipe)."""

    def _init_slides(self, sk: dict) -> None:
        self.sk = sk
        self.grasp_phases = set(self.grasp_phases) | {"slide_push", "slide_backoff"}
        m = self.engine.model
        self.fixture_body = m.body(sk["fixture"]["body"]).id
        self.fixture_geoms = self.checker.body_geoms(sk["fixture"]["body"])
        self.slide_log: list[dict] = []
        self.rejections: list[dict] = []

    def goal_xy(self) -> np.ndarray:
        return np.asarray(self.case["place"], float)

    # -- state
    def start_digest(self) -> str:
        d = self.engine.data
        h = hashlib.sha256()
        h.update(np.round(d.qpos, 12).tobytes())
        h.update(np.round(d.qvel, 12).tobytes())
        h.update(np.round(d.ctrl, 12).tobytes())
        return h.hexdigest()

    def box_state(self) -> dict:
        p, R = self.object_pose()
        return {"position": p.tolist(), "yaw_deg": float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
                "tilt_deg": float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))}

    def fixture_frame(self) -> dict:
        """Fixture frame from the rail pose and the *current* box position (see the module docstring)."""
        d = self.engine.data
        o = d.xpos[self.fixture_body][:2].copy()
        R = d.xmat[self.fixture_body].reshape(3, 3)
        ax, ay = R[:2, 0] / np.linalg.norm(R[:2, 0]), R[:2, 1] / np.linalg.norm(R[:2, 1])
        b = self.object_pose()[0][:2] - o
        v = ay if b @ ay >= 0 else -ay
        a = b @ ax
        u = ax if (a >= 0 or abs(a) < 1e-3) else -ax
        return {"origin": o, "u": u, "v": v}

    def to_fixture(self, p_xy) -> np.ndarray:
        f = self.fixture_frame()
        r = np.asarray(p_xy)[:2] - f["origin"]
        return np.array([r @ f["u"], r @ f["v"]])

    def distance_to_goal(self) -> float:
        p, _ = self.object_pose()
        return float(np.linalg.norm(p[:2] - self.goal_xy()))

    def fixture_clearance(self, geoms) -> float:
        """Plant distance (m) between the given robot geoms and the fixture."""
        m, d = self.engine.model, self.engine.data
        best = 0.5
        for a in geoms:
            for b in self.fixture_geoms:
                best = min(best, mujoco.mj_geomDistance(m, d, int(a), int(b), best, None))
        return float(best)

    # -- collision rules
    def _configure_checker(self, mode: str) -> None:
        if mode not in ("slide_near", "slide_push", "slide_release"):
            return super()._configure_checker(mode)
        c = self.checker
        c.detach()
        c.clear_allowed()
        c.set_fixed_qpos(self.engine.data.qpos)
        col, sl = self.pp["collision"], self.sk["slide"]
        c.allow(self.finger_geoms, self.table_geom_ids, float(sl["finger_table_min"]))
        if mode == "slide_near":
            c.allow(self.gripper_geoms, self.object_geoms, col["gripper_object_min"])
            return
        if mode == "slide_release":  # backing off the face: the fingers start in contact and move away
            c.allow(self.finger_geoms, self.object_geoms, -np.inf)
            c.allow(self.hand_geoms, self.object_geoms, float(sl["release_hand_object_min"]))
            return
        c.allow(self.finger_geoms, self.object_geoms, -np.inf)
        c.allow(self.hand_geoms, self.object_geoms, col["gripper_object_min"])
        c.attach(self.pp["object"]["body"], "hand")
        c.allow(self.object_geoms, self.table_geom_ids, col["object_table_min"])
        c.allow(self.object_geoms, self.fixture_geoms, float(sl["object_fixture_min"]))

    # -- rejected motions: how far were they from the fixture clearance?
    def _fixture_clearance_path(self, joint_samples) -> float:
        """Worst distance (m; negative = penetration) between the gripper and the fixture along a joint
        path, computed on the planner's model with the measured fingers/box. Diagnostic only."""
        cm, cd = self.checker.model, self.checker.data
        worst = 0.5
        for q in joint_samples:
            cd.qpos[:] = self.engine.data.qpos
            cd.qpos[self.engine.arm_qpos_adr] = q
            mujoco.mj_kinematics(cm, cd)
            for a in self.gripper_geoms:
                for b in self.fixture_geoms:
                    worst = min(worst, mujoco.mj_geomDistance(cm, cd, int(a), int(b), 0.5, None))
        return float(worst)

    def _line(self, end_position, rotation, requested, mode):
        try:
            return super()._line(end_position, rotation, requested, mode)
        except EpisodeFailure:
            try:
                seg = CartesianSegment.plan(self.kin, self.ref.reference(self.engine.time).q, end_position, rotation,
                                            requested, self.limits)
                worst, pair = 0.0, ""
                for q in seg.q_grid:  # the checker is still configured for the rejected line's mode
                    v, p = self.checker.worst_violation(q)
                    if v < worst:
                        worst, pair = v, p
                self.rejections.append({"phase": self.phase, "mode": mode, "worst_violation_mm": 1e3 * worst,
                                        "violating_pair": pair,
                                        "min_fixture_clearance_mm": 1e3 * self._fixture_clearance_path(seg.q_grid)})
            except PathInfeasible:
                pass
            raise

    # -- the slide primitive
    def resolve_slide(self, action: dict) -> dict:
        """World geometry of a slide action given the *current* box pose and fixture frame."""
        f = self.fixture_frame()
        p, R = self.object_pose()
        dirs = {"+u": f["u"], "-u": -f["u"], "+v": f["v"], "-v": -f["v"]}
        want = dirs[action["face"]]
        half = self.obj_half
        # Box faces in the world: outward normals +-x_box, +-y_box (horizontal for an upright box).
        cands = [(R[:2, 0], half[0], R[:2, 1]), (-R[:2, 0], half[0], R[:2, 1]),
                 (R[:2, 1], half[1], R[:2, 0]), (-R[:2, 1], half[1], R[:2, 0])]
        n, h, t = max(cands, key=lambda c: float(c[0] @ want))
        n, t = n / np.linalg.norm(n), t / np.linalg.norm(t)
        # Tangent sign convention: +v for u faces, +u for v faces (fixture frame).
        ref = f["v"] if action["face"] in ("+u", "-u") else f["u"]
        if t @ ref < 0:
            t = -t
        sl = self.sk["slide"]
        z = float(self.pp["table_height"]) + float(action.get("height", sl["ee_height"]))
        offset = float(action.get("contact_offset", 0.0))
        if action.get("contact") == "far_edge":  # v0.8 log-suggested maneuver: the face edge farthest from the rail
            if action["face"] not in ("+u", "-u"):
                raise ValueError("far_edge contact is defined for the u faces only")
            half_t = half[1] if h == half[0] else half[0]
            offset = half_t - float(action.get("edge_margin", 0.0))
        contact = p[:2] + n * h + t * offset
        hand = action.get("hand", "along_face")
        # along_face: finger axis along the face, the side of the nearly closed fingers presses on it;
        # across_face: finger axis along the push, the outer side of the leading finger presses on it.
        thick = float(sl["finger_extent"][hand])
        axis = t if hand == "along_face" else n
        standoff = contact + n * (thick + float(sl["standoff"]))
        end = contact + n * thick - n * float(action["distance"])
        yaw = float(np.arctan2(axis[1], axis[0]))
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # the finger axis is a line: use the yaw nearer home
        return {"normal": n.tolist(), "tangent": t.tolist(), "hand": hand, "contact_offset": offset,
                "contact": [*contact.tolist(), z],
                "standoff": [*standoff.tolist(), z], "end": [*end.tolist(), z], "hand_yaw_deg": float(np.degrees(yaw)),
                "face_alignment": float(n @ want)}

    def _gripper(self, value: float, timeout: float = 2.0):
        self.engine.set_gripper(value)
        state = {"last": self.finger_width(), "n": 0, "t0": self.engine.time}

        def stopped():
            w = self.finger_width()
            state["n"] = state["n"] + 1 if abs(w - state["last"]) < 2e-6 else 0
            state["last"] = w
            return self.engine.time - state["t0"] > 0.1 and state["n"] >= 25
        yield from self._wait(stopped, timeout, "fingers did not come to rest")

    def _settle(self, timeout: float):
        cr = self.criteria
        quiet = {"since": None}

        def settled():
            v, w = self.object_speed()
            if v < cr.settle_speed and w < 0.05:
                quiet["since"] = self.engine.time if quiet["since"] is None else quiet["since"]
                return self.engine.time - quiet["since"] >= cr.settle_time
            quiet["since"] = None
            return False
        yield from self._wait(settled, timeout, "box did not settle")

    def _slide(self, k: int, action: dict):
        sl, g = self.sk["slide"], self.pp["grasp"]
        before = self.box_state()
        before_goal = self.distance_to_goal()
        geo = self.resolve_slide(action)
        entry = {"index": k, "action": dict(action), "geometry": geo, "box_before": before,
                 "goal_distance_before_mm": 1e3 * before_goal, "t_start": float(self.engine.time)}
        self.slide_log.append(entry)
        R = top_down_rotation(np.radians(geo["hand_yaw_deg"]))
        line_t = float(self.pp["timing"]["line_time"])
        n = np.array([*geo["normal"], 0.0])
        try:
            yield from self._slide_motions(entry, geo, R, line_t, n, sl)
        except EpisodeFailure as exc:
            why = exc.reason
            rejected = ("not collision-free" in why or "planning failed" in why or "infeasible" in why)
            entry["outcome"] = "rejected" if rejected else "failed"  # rejected: refused before moving that line
            entry["failure"] = f"{exc.stage}: {why}"
            raise
        finally:
            after = self.box_state()
            entry.update(box_after=after, goal_distance_after_mm=1e3 * self.distance_to_goal(),
                         moved_mm=1e3 * float(np.linalg.norm(np.subtract(after["position"], before["position"]))),
                         t_end=float(self.engine.time))
        if after["tilt_deg"] > self.criteria.tilt_tolerance_deg:
            entry["outcome"] = "failed"
            raise EpisodeFailure("slide_observe", f"box tilted {after['tilt_deg']:.1f} deg after slide {k}")
        entry["outcome"] = "done"
        if self.forbidden_steps == 0:  # room for the ordinary grasp now? (static check, no physics)
            yaw, checks = self.best_grasp_yaw(list(self.sk.get("partial_yaws", [0.0, 90.0])))
            entry["grasp_after"] = {"feasible": yaw is not None, "checks": checks,
                                    "clearance_mm": max((c.get("clearance_to_fixture_mm") or 0.0) for c in checks)}

    def _slide_motions(self, entry, geo, R, line_t, n, sl):
        self._enter("slide_close")  # fingers nearly closed (not touching each other: that is self-contact)
        open_ctrl, open_w = float(self.pp["gripper"]["open"]), 0.08
        yield from self._gripper(open_ctrl * float(sl["finger_width"]) / open_w)
        self._enter("slide_approach")
        above = np.asarray(geo["standoff"]) + [0, 0, float(sl["approach_height"])]
        yield from self._execute(self._plan_move(above, R, "free"))
        self._enter("slide_descend")
        yield from self._execute(self._line(np.asarray(geo["standoff"]), R, line_t, "slide_near"))
        self._enter("slide_push")
        push_t = float(sl.get("push_time", 2.0))
        yield from self._execute(self._line(np.asarray(geo["end"]), R, push_t, "slide_push"),
                                 self._upright_check)
        self._enter("slide_backoff")
        back = np.asarray(geo["end"]) + n * float(sl["standoff"])
        yield from self._execute(self._line(back, R, line_t, "slide_release"))
        self._enter("slide_lift")
        yield from self._execute(self._line(back + [0, 0, float(sl["approach_height"])], R, line_t, "slide_near"))
        self._enter("slide_open")
        yield from self._gripper(self.pp["gripper"]["open"])
        self._enter("slide_observe")
        yield from self._settle(float(sl["observe_timeout"]))

    def _upright_check(self):
        _, R = self.object_pose()
        tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
        if tilt > 2 * self.criteria.tilt_tolerance_deg:
            raise EpisodeFailure("slide_push", f"box tipping ({tilt:.1f} deg) while pushed")

    # -- static grasp feasibility (no physics): would the ordinary grasp plan from here?
    def grasp_check(self, yaw_rel_deg: float = 0.0, seed: int = 7) -> dict:
        g = self.pp["grasp"]
        st = self.box_state()
        yaw = np.radians(st["yaw_deg"] + yaw_rel_deg)
        R = top_down_rotation(yaw)
        obj = np.asarray(st["position"])
        grasp = obj + np.array([0.0, 0.0, g["height_above_center"]])
        pre = grasp + np.array([0.0, 0.0, g["approach_height"]])
        out = {"yaw_rel_deg": yaw_rel_deg, "feasible": False}
        if st["tilt_deg"] > self.criteria.tilt_tolerance_deg:
            return {**out, "stage": "observe", "kind": "box_tilted", "reason": f"box tilted {st['tilt_deg']:.1f} deg"}
        self._configure_checker("free")
        q_from = self.ref.reference(self.engine.time).q
        t0 = time.perf_counter()
        plan = self.planner.plan_to_position(pre, q_from, seed=seed, rotation=R)
        out["plan_wall_s"] = time.perf_counter() - t0
        if not plan.success:
            kind = "planner_timeout" if plan.status == "timeout" else "geometric"
            return {**out, "stage": "approach", "kind": kind, "status": plan.status, "reason": plan.reason}
        try:
            seg = CartesianSegment.plan(self.kin, plan.path[-1], grasp, R, float(self.pp["timing"]["line_time"]),
                                        self.limits)
        except PathInfeasible as exc:
            return {**out, "stage": "descend", "kind": "kinematic", "reason": str(exc)}
        self._configure_checker("near_object")
        ok, why = self.checker.path_valid(seg.joint_samples())
        # Measured clearance of the open gripper to the fixture at the grasp configuration (checker model).
        cm, cd = self.checker.model, self.checker.data
        cd.qpos[:] = self.checker.base_qpos
        cd.qpos[self.engine.arm_qpos_adr] = seg.end
        mujoco.mj_kinematics(cm, cd)
        best = 0.5
        for a in self.gripper_geoms:
            for b in self.fixture_geoms:
                best = min(best, mujoco.mj_geomDistance(cm, cd, int(a), int(b), best, None))
        out.update(clearance_to_fixture_mm=1e3 * best, stage="descend")
        if not ok:
            return {**out, "kind": "geometric", "reason": why}
        return {**out, "feasible": True, "kind": None, "reason": ""}

    def best_grasp_yaw(self, yaws: list[float]) -> tuple[float | None, list[dict]]:
        checks = [self.grasp_check(y) for y in yaws]
        ok = [c for c in checks if c["feasible"]]
        return (ok[0]["yaw_rel_deg"] if ok else None), checks



class SkillEpisode(SlideSkills, PickPlaceEpisode):
    """Pick-and-place with optional preparatory slides, executed continuously in one simulation."""

    def __init__(self, cfg: dict, setup: Setup, actions: list[dict] | None = None, record_every: int = 0,
                 grasp_yaw_rel_deg: float = 0.0, stop_after_slides: bool = False):
        self.setup = setup
        case = setup.case(cfg["pick_place"])
        cfg = with_fixture(cfg, case.pop("extra_overrides"))
        super().__init__(cfg, case, record_every=record_every)
        self._init_slides(cfg["skills"])
        self.actions = list(actions or [])
        self.grasp_yaw_rel = float(grasp_yaw_rel_deg)
        self.stop_after_slides = stop_after_slides

    # -- the program: slides, then the ordinary grasp at the chosen yaw
    def _program(self):
        for k, a in enumerate(self.actions):
            if a.get("kind", "slide") == "slide":
                yield from self._slide(k, a)
            else:
                raise ValueError(a)
        if self.stop_after_slides:
            return
        st = self.box_state()
        self.metrics["grasp_box_yaw_deg"] = st["yaw_deg"]
        yield from self._pick_place(self.case["place"], np.radians(st["yaw_deg"] + self.grasp_yaw_rel))


def with_fixture(cfg: dict, extra: dict) -> dict:
    """A config copy whose environment_overrides include the setup's fixture/object poses."""
    cfg = copy.deepcopy(cfg)
    ov = cfg.setdefault("environment_overrides", {})
    for kind, entries in extra.items():
        ov.setdefault(kind, {}).update(copy.deepcopy(entries))
    return cfg


# ---------------------------------------------------------------------------------------------- rollouts


def rollout(cfg: dict, setup: Setup, candidate: dict, reference_digest: str | None = None,
            record_every: int = 0, on_step=None) -> dict:
    """Execute one candidate (slides + grasp) in a fresh, independent simulation of `setup` and measure it.

    candidate = {"slides": [slide actions], "grasp_yaw_rel_deg": float}. The fresh episode starts from the
    setup's deterministic initial state; its start digest is compared with `reference_digest`."""
    ep = SkillEpisode(cfg, setup, candidate.get("slides", []), record_every=record_every,
                      grasp_yaw_rel_deg=float(candidate.get("grasp_yaw_rel_deg", 0.0)))
    digest = ep.start_digest()
    start = ep.box_state()
    d0 = ep.distance_to_goal()
    res = ep.run(on_step=on_step)
    out = {
        "setup": setup.name, "candidate": candidate, "start_digest": digest,
        "start_state_matches": None if reference_digest is None else digest == reference_digest,
        "success": res["success"], "failure_stage": res["failure_stage"], "failure_reason": res["failure_reason"],
        "forbidden_contact_steps": res["forbidden_contact_steps"], "forbidden_events": res["forbidden_events"][:3],
        "placement_error_mm": res.get("placement_error_mm"), "sim_time_s": res["sim_time_s"],
        "wall_time_s": res["wall_time_s"], "box_start": start, "goal_distance_start_mm": 1e3 * d0,
        "slides": ep.slide_log, "planning": res["planning"][-3:],
        "n_slides": len(candidate.get("slides", [])), "rejections": ep.rejections,
    }
    done = [s for s in ep.slide_log if s.get("outcome") == "done"]
    out["slides_completed"] = len(done)
    out["physical_failure"] = any(s.get("outcome") == "failed" for s in ep.slide_log)
    # Partial credit: after a completed slide, did the box have room for a collision-free ordinary grasp?
    feas = [s for s in done if s.get("grasp_after", {}).get("feasible")]
    out["prefix_grasp_feasible_after"] = feas[0]["index"] + 1 if feas else None
    out["prefix_clearance_mm"] = max((s.get("grasp_after", {}).get("clearance_mm") or 0.0) for s in done) if done else None
    out["score"] = score(out)
    return out


def score(r: dict) -> float:
    """Rank: full valid placements first, then fewer preparatory moves, then less execution time.
    Partial attempts (exploration): credit when a completed slide left room for a collision-free ordinary
    grasp (more for fewer slides), else for the gripper-fixture clearance it created; never above a full
    placement. A physical failure (forbidden contact, tipped box, no settling) cancels the partial credit; a
    slide the planner *rejected* (refused before moving) does not."""
    if r["success"] and r["forbidden_contact_steps"] == 0:
        return 1000.0 - 100.0 * r["n_slides"] - r["sim_time_s"]
    if r["forbidden_contact_steps"] or r.get("physical_failure"):
        return 0.0
    k = r.get("prefix_grasp_feasible_after")
    if k:
        return 300.0 - 50.0 * (k - 1) + min(r.get("prefix_clearance_mm") or 0.0, 50.0)
    return min(r.get("prefix_clearance_mm") or 0.0, 50.0)


# ---------------------------------------------------------------------------------------------- recipes


RECIPE_CONVENTION = ("fixture frame: origin = rail center on the table; v = horizontal rail normal pointing "
                     "from the rail toward the box; u = along the rail toward the rail end nearer the box; "
                     "z up. face = box face whose outward normal is closest to that fixture direction "
                     "('-v' faces the rail); the fingertips push into the face (box moves along -normal). "
                     "contact_offset: m along the face from its center (+v for u faces, +u for v faces); "
                     "contact = far_edge: the u-face edge farthest from the rail (offset = half-width - edge_margin). "
                     "distance: m the fingertips travel past the face's initial position. hand: along_face | "
                     "across_face (finger axis along the face or along the push). height: end-effector height "
                     "above the table while pushing (m). grasp_yaw_rel_deg: grasp yaw relative to the box's own yaw.")


def save_recipe(path: Path, candidate: dict, meta: dict) -> dict:
    recipe = {"format": "robotics-lab-recipe/1", "reference_frame": "fixture", "convention": RECIPE_CONVENTION,
              "actions": [{"kind": "slide", **{k: s[k] for k in ("face", "contact", "edge_margin", "contact_offset",
                                                                 "distance", "hand", "height") if k in s}}
                          for s in candidate.get("slides", [])]
                         + [{"kind": "grasp", "yaw_rel_deg": float(candidate.get("grasp_yaw_rel_deg", 0.0))}],
              **meta}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recipe, indent=1))
    return recipe


def load_recipe(path: Path) -> dict:
    """Recipe JSON -> candidate dict for rollout()/SkillEpisode (validated)."""
    r = json.loads(Path(path).read_text())
    if r.get("format") != "robotics-lab-recipe/1" or r.get("reference_frame") != "fixture":
        raise ValueError(f"{path}: not a robotics-lab fixture-frame recipe")
    slides, yaw = [], 0.0
    for a in r["actions"]:
        if a["kind"] == "slide":
            if a["face"] not in FACES:
                raise ValueError(f"unknown face {a['face']}")
            sl = {"kind": "slide", "face": a["face"], "contact_offset": float(a.get("contact_offset", 0.0)),
                  "distance": float(a["distance"]), "hand": a.get("hand", "along_face")}
            for k in ("height", "edge_margin"):
                if k in a:
                    sl[k] = float(a[k])
            if a.get("contact") == "far_edge":
                sl["contact"] = "far_edge"
            slides.append(sl)
        elif a["kind"] == "grasp":
            yaw = float(a["yaw_rel_deg"])
        else:
            raise ValueError(f"unknown action {a['kind']}")
    return {"slides": slides, "grasp_yaw_rel_deg": yaw}

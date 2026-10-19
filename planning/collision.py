"""Configuration and edge collision checking for the arm, on a private model copy.

A configuration q (7 arm joint angles) is *valid* if

  1. it lies inside the joint limits shrunk by `limit_margin`, and
  2. MuJoCo's collision detection, run on private scratch data at q, reports
     no contact involving a robot body, where robot-environment pairs count
     as contacts already when they are closer than `clearance` (m).

The clearance is implemented with MuJoCo's own contact margin: the checker
compiles nothing new, it deep-copies the plant model and sets `geom_margin =
clearance` on every collidable non-robot geom. A pair's margin is the larger of
the two geoms' margins, so robot-environment pairs report contacts with
dist < clearance (and `contact.dist` is the signed distance), while robot-robot
pairs keep margin 0 (self-collision = penetration). Everything else is MuJoCo's
intended filtering, unchanged: contype/conaffinity bits, parent-child filtering,
and explicit <exclude> pairs (Menagerie link0-link1, and the robot base-table
exclude added by simulation/engine.py). The plant model is never modified.

Edges (straight joint-space segments q0 -> q1) are checked at interpolated
configurations. The number of samples comes from a configuration-independent
bound on how far any point of the robot's collision geometry can move:

    |dp| <= sum_j R_j |dq_j|,

where R_j bounds the distance from joint j's anchor to any collision geom of
the bodies it moves (chain of body offsets + geom offset + bounding radius;
triangle inequality, valid for every posture). Samples are spaced so that no
point moves more than `cartesian_step` between consecutive samples (and no
joint more than `max_joint_step`). Consequence, for robot-environment pairs:
if every sample keeps distance >= clearance, then every configuration on the
edge keeps distance >= clearance - cartesian_step / 2 (each point is within
half a step, along its path, of a sampled position; distance is 1-Lipschitz).
With the defaults (clearance 20 mm, step 10 mm) that is >= 15 mm. This holds
for MuJoCo's collision geometry (convex hulls of the meshes) and exact
distance queries; it is not a statement about the real robot. Self-collision
pairs have margin 0, so for them the check is discrete only: a brief
self-intersection between two samples could be missed (it would have to be
shallower than the motion between samples).

Nothing here reads or writes the live MjData except one read of the non-arm
joint positions (fingers) at construction.
"""

import copy
import math
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class CollisionReport:
    valid: bool
    reason: str = ""
    contacts: list[tuple[str, str, float]] = field(default_factory=list)  # (body1, body2, signed distance m)


class CollisionChecker:
    def __init__(
        self,
        model: mujoco.MjModel,
        base_qpos: np.ndarray,
        qpos_adr: np.ndarray,
        dof_adr: np.ndarray,
        robot_bodies: list[int],
        joint_limits: np.ndarray,
        clearance: float = 0.02,
        cartesian_step: float = 0.01,
        max_joint_step: float = 0.05,
        limit_margin: float = 0.05,
    ):
        if clearance < 0 or cartesian_step <= 0 or max_joint_step <= 0:
            raise ValueError("clearance must be >= 0, cartesian_step and max_joint_step > 0")
        self.model = copy.deepcopy(model)
        self.data = mujoco.MjData(self.model)
        self.base_qpos = np.array(base_qpos, dtype=float)
        self.qpos_adr = np.asarray(qpos_adr)
        self.robot_bodies = set(int(b) for b in robot_bodies)
        self.clearance = float(clearance)
        self.cartesian_step = float(cartesian_step)
        self.max_joint_step = float(max_joint_step)
        self.limit_margin = float(limit_margin)
        limits = np.asarray(joint_limits, dtype=float)
        self.q_min, self.q_max = limits[:, 0] + limit_margin, limits[:, 1] - limit_margin

        m = self.model
        self._is_robot_geom = np.array([m.geom_bodyid[g] in self.robot_bodies for g in range(m.ngeom)])
        collidable = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        env = collidable & ~self._is_robot_geom
        m.geom_margin[env] = np.maximum(m.geom_margin[env], self.clearance)
        # MuJoCo's midphase (per-body BVH culling, used for multi-geom bodies such as the
        # fingers) does not account for the other geom's margin: in MuJoCo 3.16 it dropped a
        # finger-wall pair 8.5 mm apart under a 20 mm margin. Without it every pair that passes
        # the (margin-aware) broadphase reaches the narrowphase. See docs/research/v0.5-results.md.
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
        self.lever_arms = self._lever_arms(np.asarray(dof_adr))
        self.config_checks = 0  # configurations evaluated by MuJoCo (all calls)

    @classmethod
    def from_engine(cls, engine, **kwargs) -> "CollisionChecker":
        """Checker for the engine's plant geometry. Fingers (and any other non-arm
        joints) stay at their current positions, e.g. the open gripper."""
        return cls(engine.model, engine.data.qpos, engine.arm_qpos_adr, engine.arm_dof_adr,
                   engine._robot_body_ids(), engine.joint_limits, **kwargs)

    # ------------------------------------------------------------------ geometry bound

    def _lever_arms(self, dof_adr: np.ndarray) -> np.ndarray:
        """R_j: upper bound on the distance from joint j's anchor to any robot collision geom it moves."""
        m = self.model
        geoms = [g for g in range(m.ngeom) if self._is_robot_geom[g] and (m.geom_contype[g] or m.geom_conaffinity[g])]
        out = np.zeros(len(dof_adr))
        for j, dof in enumerate(dof_adr):
            jnt = m.dof_jntid[dof]
            jbody = m.jnt_bodyid[jnt]
            anchor = np.linalg.norm(m.jnt_pos[jnt])
            best = 0.0
            for g in geoms:
                b = m.geom_bodyid[g]
                chain, ok = 0.0, False
                while b > 0:  # walk up to the joint's body, summing link offsets
                    if b == jbody:
                        ok = True
                        break
                    chain += np.linalg.norm(m.body_pos[b])
                    for k in range(m.body_jntnum[b]):  # slide joints shift the body further
                        jk = m.body_jntadr[b] + k
                        if m.jnt_type[jk] == mujoco.mjtJoint.mjJNT_SLIDE:
                            chain += np.abs(m.jnt_range[jk]).max()
                        else:
                            chain += 2.0 * np.linalg.norm(m.jnt_pos[jk])  # hinge off the body origin
                    b = m.body_parentid[b]
                if ok:
                    best = max(best, anchor + chain + np.linalg.norm(m.geom_pos[g]) + m.geom_rbound[g])
            out[j] = best
        return out

    def motion_bound(self, q0: np.ndarray, q1: np.ndarray) -> float:
        """Upper bound (m) on the distance any robot collision point travels along q0 -> q1."""
        return float(self.lever_arms @ np.abs(np.asarray(q1) - np.asarray(q0)))

    def edge_samples(self, q0: np.ndarray, q1: np.ndarray) -> int:
        """Number of intervals the edge q0 -> q1 is split into for checking."""
        dq = np.abs(np.asarray(q1) - np.asarray(q0))
        n = max(self.motion_bound(q0, q1) / self.cartesian_step, float(dq.max()) / self.max_joint_step)
        return max(1, math.ceil(n - 1e-12))

    # ------------------------------------------------------------------ configurations

    def within_limits(self, q: np.ndarray) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.q_min - 1e-12) and np.all(q <= self.q_max + 1e-12))

    def _collide(self, q: np.ndarray) -> None:
        d = self.data
        d.qpos[:] = self.base_qpos
        d.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_collision(self.model, d)
        self.config_checks += 1

    def _robot_contacts(self):
        m, d = self.model, self.data
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 in self.robot_bodies or b2 in self.robot_bodies:
                yield b1, b2, float(c.dist)

    def in_collision(self, q: np.ndarray) -> bool:
        """True if q penetrates or comes closer than the clearance (ignores joint limits)."""
        self._collide(q)
        return next(self._robot_contacts(), None) is not None

    def is_valid(self, q: np.ndarray) -> bool:
        return self.within_limits(q) and not self.in_collision(q)

    def check(self, q: np.ndarray) -> CollisionReport:
        """Validity of q with a human-readable reason and the offending contacts."""
        q = np.asarray(q, dtype=float)
        if q.shape != self.q_min.shape:
            return CollisionReport(False, f"expected {len(self.q_min)} joint angles, got shape {q.shape}")
        bad = np.nonzero((q < self.q_min - 1e-12) | (q > self.q_max + 1e-12))[0]
        if bad.size:
            j = int(bad[0])
            return CollisionReport(False, f"joint {j + 1} = {q[j]:.4f} outside [{self.q_min[j]:.4f}, {self.q_max[j]:.4f}] "
                                          f"(limits minus {self.limit_margin} rad margin)")
        self._collide(q)
        m = self.model
        contacts = [(m.body(b1).name, m.body(b2).name, dist) for b1, b2, dist in self._robot_contacts()]
        if not contacts:
            return CollisionReport(True)
        b1, b2, dist = min(contacts, key=lambda c: c[2])
        what = "collision" if dist <= 0 else f"within clearance ({1e3 * dist:.1f} mm < {1e3 * self.clearance:.0f} mm)"
        return CollisionReport(False, f"{what}: {b1}-{b2}", contacts)

    def min_distance(self, q: np.ndarray) -> float:
        """Smallest robot-environment distance (m) at q, capped at the clearance (= "at least
        this much"); negative = penetration depth. Self-contacts are ignored here."""
        self._collide(q)
        m = self.model
        best = self.clearance
        for c in self.data.contact[: self.data.ncon]:
            r1, r2 = self._is_robot_geom[c.geom1], self._is_robot_geom[c.geom2]
            if r1 != r2:
                best = min(best, float(c.dist))
        return best

    # ------------------------------------------------------------------ edges

    def edge_valid(self, q0: np.ndarray, q1: np.ndarray, check_endpoints: bool = False) -> bool:
        """True if the straight joint-space edge q0 -> q1 is valid at every sample.
        Interior samples are visited coarse-to-fine (midpoint first), so blocked
        edges are usually rejected after a few checks."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if check_endpoints and not (self.is_valid(q0) and self.is_valid(q1)):
            return False
        if not (self.within_limits(q0) and self.within_limits(q1)):  # the box is convex: endpoints suffice
            return False
        n = self.edge_samples(q0, q1)
        dq = q1 - q0
        for i in _coarse_to_fine(n):
            if self.in_collision(q0 + dq * (i / n)):
                return False
        return True

    def first_invalid(self, q0: np.ndarray, q1: np.ndarray) -> float | None:
        """Fraction s in (0, 1] of the first invalid sample walking from q0 (None if the edge is valid)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = self.edge_samples(q0, q1)
        for i in range(1, n + 1):
            q = q0 + (q1 - q0) * (i / n)
            if not self.is_valid(q):
                return i / n
        return None

    def path_valid(self, path: list[np.ndarray]) -> tuple[bool, str]:
        """Check every vertex and every edge of a joint-space path."""
        for k, q in enumerate(path):
            rep = self.check(q)
            if not rep.valid:
                return False, f"vertex {k}: {rep.reason}"
        for k in range(len(path) - 1):
            if not self.edge_valid(path[k], path[k + 1]):
                s = self.first_invalid(path[k], path[k + 1])
                where = "" if s is None else f" at s = {s:.3f}"
                return False, f"edge {k} -> {k + 1} blocked{where}"
        return True, ""


def _coarse_to_fine(n: int):
    """Interior indices 1..n-1 in bisection order (n/2, n/4, 3n/4, ...), each once."""
    if n < 2:
        return
    seen = set()
    step = n
    while step >= 1:
        for i in range(step // 2 if step > 1 else 1, n, max(step, 1)):
            if 0 < i < n and i not in seen:
                seen.add(i)
                yield i
        if step == 1:
            break
        step //= 2
    for i in range(1, n):  # anything the halving missed (n not a power of two)
        if i not in seen:
            yield i

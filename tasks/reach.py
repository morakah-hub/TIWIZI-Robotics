"""Reach a sequence of Cartesian end-effector targets (x, y, z).

The task resolves each target to a joint configuration through an injected
planner (inverse kinematics + collision checks, see simulation/kinematics.py),
then produces the same smooth joint references as JointTargetTask (with the
same optional feasibility-checked time scaling): move, hold, next target. Targets that cannot be reached
(out of reach, IK failure, collision at the goal or along the path) are
skipped and recorded with the reason; the arm never moves towards them.
The task produces references only; it never moves the robot itself.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from tasks.joint_target import JointTargetTask, Reference


@dataclass
class TargetPlan:
    name: str
    position: np.ndarray        # requested end-effector position (m, world frame)
    reachable: bool
    q: np.ndarray | None        # joint solution if reachable
    ik_error: float             # IK end-effector error (m)
    reason: str = ""
    waypoint_index: int | None = None  # index in the joint waypoints if reachable


class CartesianReachTask:
    def __init__(
        self,
        targets: list[tuple[str, np.ndarray]],
        start_q: np.ndarray,
        plan: Callable,  # plan(target_xyz, q_from) -> IKResult-like (q, success, error, reason)
        move_time: float = 3.0,
        hold_time: float = 1.0,
        joint_limits: np.ndarray | None = None,
        **timing,  # profile, limits, torque_fn, torque_limits: see JointTargetTask
    ):
        if not targets:
            raise ValueError("Need at least one Cartesian target")
        self.plans: list[TargetPlan] = []
        waypoints = [np.asarray(start_q, dtype=float)]
        for name, pos in targets:
            pos = np.asarray(pos, dtype=float)
            if pos.shape != (3,):
                raise ValueError(f"Target '{name}' must be [x, y, z], got {pos.tolist()}")
            res = plan(pos, waypoints[-1])
            tp = TargetPlan(name, pos, bool(res.success), res.q if res.success else None, res.error, res.reason)
            if res.success:
                tp.waypoint_index = len(waypoints)
                waypoints.append(np.asarray(res.q, dtype=float))
            self.plans.append(tp)
        if len(waypoints) == 1:  # nothing reachable: hold the start configuration
            waypoints.append(waypoints[0].copy())
        self.joint_task = JointTargetTask(waypoints, move_time, hold_time, joint_limits, loop=False, **timing)
        self.waypoints = self.joint_task.waypoints
        self.move_time, self.hold_time = move_time, hold_time
        # End-effector goal shown for each joint waypoint (index 0 = start).
        self.waypoint_targets: list[np.ndarray | None] = [None] * len(self.waypoints)
        for tp in self.reachable:
            self.waypoint_targets[tp.waypoint_index] = tp.position

    @property
    def reachable(self) -> list[TargetPlan]:
        return [p for p in self.plans if p.reachable]

    @property
    def rejected(self) -> list[TargetPlan]:
        return [p for p in self.plans if not p.reachable]

    @property
    def segment_time(self) -> float:
        return self.joint_task.segment_time

    @property
    def num_segments(self) -> int:
        return self.joint_task.num_segments

    @property
    def segments(self):
        return self.joint_task.segments

    def segment_bounds(self, k: int) -> tuple[float, float, float]:
        return self.joint_task.segment_bounds(k)

    def timing_report(self) -> list[dict]:
        return self.joint_task.timing_report()

    @property
    def duration(self) -> float:
        return self.joint_task.duration

    def hold_end_time(self, plan: TargetPlan) -> float:
        """Time at the end of the hold at this target (end of its segment)."""
        return self.joint_task.segment_bounds(plan.waypoint_index - 1)[2]

    def reference(self, t: float) -> Reference:
        return self.joint_task.reference(t)

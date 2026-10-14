"""Cycle the arm through a list of joint-space waypoints.

Each segment is a quintic (minimum-jerk) interpolation from the previous
waypoint to the next, so position, velocity and acceleration are continuous
and start/end at rest. After each move the reference holds still for
`hold_time` seconds. The task only produces references; it never moves the
robot itself.
"""

from dataclasses import dataclass

import numpy as np


def min_jerk(s: float) -> tuple[float, float]:
    """Return (position, d/ds) of the minimum-jerk profile for s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = 30 * s**2 - 60 * s**3 + 30 * s**4
    return pos, vel


@dataclass
class Reference:
    q: np.ndarray
    qd: np.ndarray
    waypoint_index: int  # index of the waypoint currently being approached or held


class JointTargetTask:
    def __init__(
        self,
        waypoints: list[list[float]] | np.ndarray,
        move_time: float = 3.0,
        hold_time: float = 1.0,
        joint_limits: np.ndarray | None = None,
        loop: bool = True,
    ):
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or len(self.waypoints) < 2:
            raise ValueError("Need at least two waypoints, each a list of joint angles")
        if move_time <= 0 or hold_time < 0:
            raise ValueError("move_time must be > 0 and hold_time >= 0")
        if joint_limits is not None:
            lo, hi = joint_limits[:, 0], joint_limits[:, 1]
            bad = np.argwhere((self.waypoints < lo) | (self.waypoints > hi))
            if bad.size:
                w, j = bad[0]
                raise ValueError(
                    f"Waypoint {w} joint {j + 1} = {self.waypoints[w, j]:.4f} "
                    f"outside limits [{lo[j]:.4f}, {hi[j]:.4f}]"
                )
        self.move_time = move_time
        self.hold_time = hold_time
        self.loop = loop

    @property
    def segment_time(self) -> float:
        return self.move_time + self.hold_time

    @property
    def num_segments(self) -> int:
        n = len(self.waypoints)
        return n if self.loop else n - 1

    @property
    def duration(self) -> float:
        """Duration of one pass through all segments."""
        return self.num_segments * self.segment_time

    def reference(self, t: float) -> Reference:
        """Joint reference at time t. Starts at waypoint 0 and moves to 1, 2, ..."""
        n = len(self.waypoints)
        k = int(t // self.segment_time)
        if self.loop:
            k %= n
        elif k >= n - 1:
            return Reference(self.waypoints[-1].copy(), np.zeros(self.waypoints.shape[1]), n - 1)

        start = self.waypoints[k]
        goal_index = (k + 1) % n
        goal = self.waypoints[goal_index]
        local_t = t % self.segment_time
        s, ds = min_jerk(local_t / self.move_time)
        if local_t >= self.move_time:
            ds = 0.0
        q = start + (goal - start) * s
        qd = (goal - start) * ds / self.move_time
        return Reference(q, qd, goal_index)

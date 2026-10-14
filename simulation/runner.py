"""Closed-loop simulation runner: task reference -> controller -> actuators -> physics.

Each physics step (model.opt.timestep):
  1. read measured arm state from MjData
  2. task produces the joint reference for the current time
  3. controller turns (reference, measurement) into actuator commands
  4. mj_step integrates the dynamics
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from controllers.pid import JointPIDController
from simulation.engine import PROJECT_ROOT, SimulationEngine
from tasks.joint_target import JointTargetTask

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class RunLog:
    time: list[float] = field(default_factory=list)
    q: list[np.ndarray] = field(default_factory=list)
    q_ref: list[np.ndarray] = field(default_factory=list)
    ee: list[np.ndarray] = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in vars(self).items()}


class SimulationRunner:
    def __init__(self, config: dict):
        self.config = config
        self.engine = SimulationEngine(config.get("environment", "table"))

        task_cfg = config["task"]
        waypoints = task_cfg["waypoints"]
        self.waypoint_names = list(waypoints)
        self.task = JointTargetTask(
            list(waypoints.values()),
            move_time=task_cfg.get("move_time", 3.0),
            hold_time=task_cfg.get("hold_time", 1.0),
            joint_limits=self.engine.joint_limits,
            loop=task_cfg.get("loop", True),
        )

        ctrl_cfg = config["controller"]
        self.controller = JointPIDController(
            dof=self.engine.robot.dof,
            kp=ctrl_cfg.get("kp", 0.5),
            ki=ctrl_cfg.get("ki", 5.0),
            kd=ctrl_cfg.get("kd", 0.0),
            velocity_feedforward=ctrl_cfg.get("velocity_feedforward", 0.1),
            integral_limit=ctrl_cfg.get("integral_limit", 0.05),
            ctrl_limits=self.engine.ctrl_limits,
        )

        # Cartesian position of each waypoint, shown by the target marker.
        self.waypoint_ee = np.array(
            [self.engine.forward_kinematics(q) for q in self.task.waypoints]
        )
        self.reset()

    def reset(self) -> None:
        self.engine.reset(self.task.waypoints[0])
        self.engine.set_gripper(self.config.get("gripper", 255))
        self.controller.reset()
        self.engine.set_target_marker(self.waypoint_ee[0])
        self.engine.forward()

    def step(self) -> None:
        """Advance one control + physics step."""
        e = self.engine
        ref = self.task.reference(e.time)
        ctrl = self.controller.compute(e.arm_qpos(), e.arm_qvel(), ref.q, ref.qd, e.dt)
        e.set_arm_command(ctrl)
        e.set_target_marker(self.waypoint_ee[ref.waypoint_index])
        e.step()

    def run_headless(self, duration: float, log_every: int = 10) -> RunLog:
        log = RunLog()
        n = int(round(duration / self.engine.dt))
        for i in range(n):
            self.step()
            if i % log_every == 0:
                log.time.append(self.engine.time)
                log.q.append(self.engine.arm_qpos())
                log.q_ref.append(self.task.reference(self.engine.time).q)
                log.ee.append(self.engine.ee_position())
        return log

    def run_viewer(self, duration: float | None = None) -> None:
        """Run in MuJoCo's built-in interactive viewer, synced to wall-clock time."""
        import mujoco.viewer

        realtime = self.config.get("viewer", {}).get("realtime", True)
        m, d = self.engine.model, self.engine.data
        threads_before = set(threading.enumerate())
        try:
            with mujoco.viewer.launch_passive(m, d) as viewer:
                self._viewer_loop(viewer, duration, realtime)
        finally:
            # MuJoCo's passive viewer keeps tearing down its OpenGL context on a
            # background thread after close(). Exiting the interpreter before it
            # finishes crashes with an access violation on Windows, so wait for it.
            for thread in set(threading.enumerate()) - threads_before:
                thread.join(timeout=5.0)

    def _viewer_loop(self, viewer, duration: float | None, realtime: bool) -> None:
        d = self.engine.data
        steps_per_frame = max(1, int(round((1 / 60) / self.engine.dt)))  # ~60 FPS
        start_wall, start_sim = time.perf_counter(), d.time
        while viewer.is_running():
            if duration is not None and d.time - start_sim >= duration:
                break
            frame_start = time.perf_counter()
            for _ in range(steps_per_frame):
                self.step()
            viewer.sync()
            if realtime:
                lag = (d.time - start_sim) - (time.perf_counter() - start_wall)
                if lag > 0:
                    time.sleep(lag)
            elif (elapsed := time.perf_counter() - frame_start) < 1 / 60:
                time.sleep(1 / 60 - elapsed)

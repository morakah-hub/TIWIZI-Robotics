"""Robotics Lab entry point.

    python main.py                       # interactive MuJoCo viewer (controller from config)
    python main.py --controller mpc      # viewer, model predictive control
    python main.py --headless --duration 12 --controller pid
    python benchmark.py                  # headless PID vs MPC comparison
"""

import argparse

import numpy as np

from controllers.mpc import JointMPCController
from controllers.torque_mpc import TorqueMPCController
from simulation.runner import SimulationRunner, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Robotics Lab: Franka Panda in MuJoCo")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--environment", default=None, help="Override environment: table | empty | obstacles")
    parser.add_argument("--headless", action="store_true", help="Run without the viewer and print a summary")
    parser.add_argument("--duration", type=float, default=None, help="Simulated seconds to run")
    parser.add_argument(
        "--controller",
        choices=["pid", "mpc", "ctc", "torque_mpc"],
        default=None,
        help="Override controller: pid/mpc use position servos, ctc/torque_mpc use torque motors",
    )
    parser.add_argument("--control-rate", type=float, default=None, help="MPC update rate in Hz (e.g. 50 or 100)")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.environment:
        config["environment"] = args.environment
    if args.controller:
        config["controller"]["type"] = {"pid": "joint_pid", "mpc": "joint_mpc", "ctc": "torque_ctc",
                                        "torque_mpc": "torque_mpc"}[args.controller]
    if args.control_rate:
        section = "torque_mpc" if config["controller"]["type"] == "torque_mpc" else "mpc"
        config["controller"].setdefault(section, {})["control_rate_hz"] = args.control_rate
    runner = SimulationRunner(config)
    engine = runner.engine
    print(
        f"Loaded '{config['environment']}' environment: nq={engine.model.nq}, "
        f"nu={engine.model.nu}, dt={engine.dt}s, waypoints={runner.waypoint_names}"
    )
    print(f"Controller: {type(runner.controller).__name__} ({engine.robot.actuation} actuators)")

    if not args.headless:
        print("Opening MuJoCo viewer. Close the window to exit.")
        runner.run_viewer(args.duration)
        return

    duration = args.duration or runner.task.duration
    log = runner.run_headless(duration).arrays()
    err = np.abs(log["q"] - log["q_ref"]).max(axis=1)
    print(f"Simulated {engine.time:.2f}s ({len(log['time'])} samples)")
    print(f"Max |q - q_ref| tracking error: {err.max():.4f} rad")
    print(f"Final arm qpos: {np.round(engine.arm_qpos(), 4).tolist()}")
    print(f"Final end-effector position: {np.round(engine.ee_position(), 4).tolist()}")
    print(f"Robot contacts at end: {engine.robot_contacts() or 'none'}")
    if isinstance(runner.controller, (JointMPCController, TorqueMPCController)):
        stats = runner.controller.stats.summary(runner.controller.control_period)
        print("MPC: " + ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()))


if __name__ == "__main__":
    main()

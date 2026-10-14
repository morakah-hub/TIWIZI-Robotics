"""Robotics Lab entry point.

    python main.py                       # interactive MuJoCo viewer
    python main.py --headless --duration 12
"""

import argparse

import numpy as np

from simulation.runner import SimulationRunner, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Robotics Lab: Franka Panda in MuJoCo")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument("--environment", default=None, help="Override environment: table | empty | obstacles")
    parser.add_argument("--headless", action="store_true", help="Run without the viewer and print a summary")
    parser.add_argument("--duration", type=float, default=None, help="Simulated seconds to run")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.environment:
        config["environment"] = args.environment
    runner = SimulationRunner(config)
    engine = runner.engine
    print(
        f"Loaded '{config['environment']}' environment: nq={engine.model.nq}, "
        f"nu={engine.model.nu}, dt={engine.dt}s, waypoints={runner.waypoint_names}"
    )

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


if __name__ == "__main__":
    main()

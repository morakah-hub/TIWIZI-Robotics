"""Profile MPC updates (servo MPC and torque MPC) on the demo trajectory.

    python tools/profile_mpc.py [seconds]

Prints the per-update time split (linearization, QP data, OSQP) and the top
cProfile entries for each controller.
"""

import cProfile
import pstats
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.runner import SimulationRunner, load_config  # noqa: E402

DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 6.0


def timed(obj, name, bucket):
    fn = getattr(obj, name)

    def wrapper(*a, **k):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        bucket.append(time.perf_counter() - t0)
        return out

    setattr(obj, name, wrapper)


for kind in ("joint_mpc", "torque_mpc"):
    cfg = load_config()
    cfg["controller"] = {**cfg["controller"], "type": kind}
    r = SimulationRunner(cfg)
    c = r.controller
    lin, grav = [], []
    timed(c.model, "linearize", lin)
    timed(c.model, "gravity_torque", grav)
    prof = cProfile.Profile()
    prof.enable()
    r.run_headless(DURATION)
    prof.disable()
    s = c.stats.summary(c.control_period)
    upd = np.array([u.update_time for u in c.stats.updates])
    solve = np.array([u.solve_time for u in c.stats.updates])
    n = len(upd)
    print(f"\n=== {kind}: {n} updates, horizon {c.N}, {1 / c.control_period:.0f} Hz")
    print(f"  update total  mean {1e3 * upd.mean():6.2f} ms  p95 {1e3 * np.percentile(upd, 95):6.2f} ms")
    print(f"  linearize     mean {1e3 * np.mean(lin):6.2f} ms")
    print(f"  gravity       mean {1e3 * np.sum(grav) / n:6.2f} ms per update")
    print(f"  OSQP          mean {1e3 * solve.mean():6.2f} ms  (iterations {s['mean_iterations']:.0f})")
    print(f"  rest (QP data, bookkeeping) mean {1e3 * (upd.mean() - np.mean(lin) - solve.mean() - np.sum(grav) / n):6.2f} ms")
    pstats.Stats(prof).sort_stats("cumulative").print_stats(14)

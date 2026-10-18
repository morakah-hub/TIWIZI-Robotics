"""Run benchmark scenarios for MPC config variants (overrides of controller.mpc).

    python tools/sweep_mpc_variants.py <scenario>[,<scenario>...] '<name>=<json override>' ...
"""

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.benchmark import BENCHMARK_CONFIG, deep_merge, run_case, scenario_config  # noqa: E402
from simulation.runner import load_config  # noqa: E402

bench = yaml.safe_load(open(BENCHMARK_CONFIG))
base = load_config()
scenarios = sys.argv[1].split(",")
for arg in sys.argv[2:]:
    name, override = arg.split("=", 1)
    for sc in scenarios:
        ctrl = override_ctrl = json.loads(override)
        controller = ctrl.pop("_controller", "mpc")
        cfg = scenario_config(base, bench, controller, sc)
        cfg["controller"]["mpc"] = deep_merge(cfg["controller"].get("mpc", {}), ctrl)
        m, _ = run_case(cfg, bench["scenarios"][sc], 0.002)
        print(f"{sc:11s} {name:22s} rms {1e3 * m['rms_error_rad']:7.3f} max {1e3 * m['max_error_rad']:7.2f} mrad "
              f"sat {m['torque_saturation_fraction']:.2f} v-viol {m['velocity_limit_violation_steps']:4d} "
              f"fb {m.get('mpc_fallbacks', 0):4d}/{m.get('mpc_updates', 0)} solve {m.get('mpc_solve_time_mean_ms', 0):5.1f}/"
              f"{m.get('mpc_solve_time_p95_ms', 0):5.1f} ms overrun {m['deadline_overruns']}", flush=True)

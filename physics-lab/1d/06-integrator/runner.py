import os
import sys

for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_thread_var] = "1"

import argparse
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np

import dynamics
import evaluate
import identify
import sensors

TRAIN_N = 15000
TRAIN_SAMPLE_SEED = 119
TRAIN_FIT_SEED = 220

EVAL_N = 400
EVAL_SEED = 82071

GALLERY_N = 36
GALLERY_SEED = 42035
GALLERY_GOAL_SEED = 42036
GOAL_MIN = 0.15
GOAL_MAX = 0.45

EXPECTED_METRIC_KEYS = (
    "n",
    "seed",
    "mass_mae_g",
    "b_mae",
    "k_mae",
    "temp_mae",
    "adaptive_mae_mm",
    "baseline_mae_mm",
    "adaptive_hit_pct",
    "baseline_hit_pct",
    "paired_gain_ci_mm",
    "forecast_mae_mm",
    "baseline_forecast_mae_mm",
    "speed_mae",
    "no_contact_pct",
    "worst_error_mm",
)


def to_builtin(obj):
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not np.isfinite(val):
            raise ValueError(f"Non-finite float encountered: {val}")
        return val
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        raise ValueError(f"Non-finite float encountered: {obj}")
    return obj


def write_json(path, data, compact=False):
    if compact:
        text = json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n"
    else:
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return len(text.encode("utf-8"))


def write_data_js(path, payload):
    text = "window.LAB=" + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return len(text.encode("utf-8"))


def build_gallery_cases(model):
    n_pucks = GALLERY_N * 2
    p_raw, x_raw = sensors.sample(n_pucks, GALLERY_SEED)
    p_arr = np.asarray(p_raw, dtype=np.float64)
    x_arr = np.asarray(x_raw, dtype=np.float64)
    if p_arr.shape != (n_pucks, 4) or x_arr.shape != (n_pucks, 16):
        raise ValueError(
            f"Unexpected gallery sample shapes: P={p_arr.shape}, X={x_arr.shape}"
        )

    est_arr = np.asarray(identify.predict(model, x_arr), dtype=np.float64)
    if est_arr.shape != (n_pucks, 4):
        raise ValueError(f"Unexpected prediction shape: {est_arr.shape}")

    truth_pairs = p_arr.reshape(GALLERY_N, 2, 4)
    obs_pairs = x_arr.reshape(GALLERY_N, 2, 16)
    est_pairs = est_arr.reshape(GALLERY_N, 2, 4)

    rng = np.random.default_rng(GALLERY_GOAL_SEED)
    goals = rng.uniform(GOAL_MIN, GOAL_MAX, size=GALLERY_N).astype(np.float64)

    forces = np.asarray(dynamics.choose(est_pairs, goals), dtype=np.float64).reshape(GALLERY_N)
    ref_trajs = np.asarray(dynamics.rollout(truth_pairs, forces), dtype=np.float64)
    pred_trajs = np.asarray(dynamics.rollout(est_pairs, forces), dtype=np.float64)

    expected_traj_shape = (GALLERY_N, 41, 5)
    if ref_trajs.shape != expected_traj_shape or pred_trajs.shape != expected_traj_shape:
        raise ValueError(
            f"Unexpected rollout shapes: ref={ref_trajs.shape}, pred={pred_trajs.shape}"
        )

    cases = []
    for idx in range(GALLERY_N):
        cases.append(
            {
                "id": idx + 1,
                "truth": truth_pairs[idx].tolist(),
                "obs": obs_pairs[idx].tolist(),
                "est": est_pairs[idx].tolist(),
                "goal": float(goals[idx]),
                "force": float(forces[idx]),
                "referenceTrajectory": ref_trajs[idx].tolist(),
                "predictedTrajectory": pred_trajs[idx].tolist(),
            }
        )
    return to_builtin(cases)


def print_metrics(metrics):
    print("[metrics] evaluation summary:")
    ordered_keys = list(EXPECTED_METRIC_KEYS) + [
        k for k in metrics.keys() if k not in EXPECTED_METRIC_KEYS
    ]
    for key in ordered_keys:
        if key not in metrics:
            continue
        val = metrics[key]
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        elif isinstance(val, list) and all(isinstance(v, (int, float)) for v in val):
            formatted = ", ".join(f"{float(v):.4f}" for v in val)
            print(f"  {key}: [{formatted}]")
        else:
            print(f"  {key}: {val}")


def run(reuse=False):
    t_total = time.perf_counter()
    model_path = BASE_DIR / "model.json"
    metrics_path = BASE_DIR / "metrics.json"
    cases_path = BASE_DIR / "cases.json"
    data_js_path = BASE_DIR / "data.js"

    if reuse:
        t0 = time.perf_counter()
        if not model_path.exists():
            raise FileNotFoundError(
                f"--reuse requested but saved model does not exist: {model_path}"
            )
        model = json.loads(model_path.read_text(encoding="utf-8"))
        model_clean = to_builtin(model)
        dt_load = time.perf_counter() - t0
        print(f"[phase] reuse model loaded from {model_path.name} ({dt_load:.3f}s)")
    else:
        t0 = time.perf_counter()
        p_train, x_train = sensors.sample(TRAIN_N, TRAIN_SAMPLE_SEED)
        p_train = np.asarray(p_train, dtype=np.float64)
        x_train = np.asarray(x_train, dtype=np.float64)
        if p_train.shape != (TRAIN_N, 4) or x_train.shape != (TRAIN_N, 16):
            raise ValueError(
                f"Unexpected training sample shapes: P={p_train.shape}, X={x_train.shape}"
            )
        dt_sample = time.perf_counter() - t0
        print(
            f"[phase] sample train n={TRAIN_N} seed={TRAIN_SAMPLE_SEED} ({dt_sample:.3f}s)"
        )

        t0 = time.perf_counter()
        model = identify.train(x_train, p_train, TRAIN_FIT_SEED)
        model_clean = to_builtin(model)
        dt_train = time.perf_counter() - t0
        print(f"[phase] train seed={TRAIN_FIT_SEED} ({dt_train:.3f}s)")

        model_bytes = write_json(model_path, model_clean, compact=False)
        print(f"[phase] export {model_path.name} ({model_bytes} bytes)")

    t0 = time.perf_counter()
    metrics = evaluate.evaluate(model, EVAL_SEED, EVAL_N)
    metrics_clean = to_builtin(metrics)
    dt_eval = time.perf_counter() - t0
    print(f"[phase] evaluate n={EVAL_N} seed={EVAL_SEED} ({dt_eval:.3f}s)")

    missing_keys = [k for k in EXPECTED_METRIC_KEYS if k not in metrics_clean]
    if missing_keys:
        print(f"[warn] missing expected metric keys: {missing_keys}")

    t0 = time.perf_counter()
    cases_clean = build_gallery_cases(model)
    dt_gallery = time.perf_counter() - t0
    print(
        f"[phase] gallery cases n={GALLERY_N} seed={GALLERY_SEED} ({dt_gallery:.3f}s)"
    )

    t0 = time.perf_counter()
    metrics_bytes = write_json(metrics_path, metrics_clean, compact=False)
    cases_bytes = write_json(cases_path, cases_clean, compact=True)
    lab_payload = {
        "model": model_clean,
        "metrics": metrics_clean,
        "cases": cases_clean,
    }
    data_js_bytes = write_data_js(data_js_path, lab_payload)
    dt_export = time.perf_counter() - t0
    print(
        f"[phase] export {metrics_path.name} ({metrics_bytes} bytes), "
        f"{cases_path.name} ({cases_bytes} bytes), "
        f"{data_js_path.name} ({data_js_bytes} bytes) ({dt_export:.3f}s)"
    )

    print_metrics(metrics_clean)
    dt_total = time.perf_counter() - t_total
    print(f"[done] total elapsed {dt_total:.3f}s")
    return lab_payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run TIWIZI adaptive physics lab pipeline."
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Skip training and reuse saved model.json for evaluation and gallery export.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(reuse=args.reuse)


if __name__ == "__main__":
    main()

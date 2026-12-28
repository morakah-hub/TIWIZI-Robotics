import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import dynamics
import identify
import sensors

DT = 0.005
PROBE_FORCE = 1.6
PROBE_PULSE_STEPS = 20
PROBE_TOTAL_STEPS = 120
PROBE_SAMPLE_STRIDE = 10
PROBE_X0 = 0.1

M_BOUNDS = (0.16, 0.65)
B_BOUNDS = (0.45, 1.50)
K_BOUNDS = (300.0, 2200.0)
T_BOUNDS = (18.0, 52.0)

B_STEP = 0.005
B_COUNT = 211
PRIOR_P = np.array([0.405, 0.975, 1250.0, 35.0], dtype=np.float64)


def build_templates():
    b_grid = B_BOUNDS[0] + B_STEP * np.arange(B_COUNT, dtype=np.float64)
    n_samples = PROBE_TOTAL_STEPS // PROBE_SAMPLE_STRIDE + 1
    templates = np.zeros((B_COUNT, n_samples), dtype=np.float64)
    v = np.zeros(B_COUNT, dtype=np.float64)
    u = np.zeros(B_COUNT, dtype=np.float64)
    for step in range(1, PROBE_TOTAL_STEPS + 1):
        force = PROBE_FORCE if step <= PROBE_PULSE_STEPS else 0.0
        v = v + DT * (force - b_grid * v)
        u = u + DT * v
        if step % PROBE_SAMPLE_STRIDE == 0:
            templates[:, step // PROBE_SAMPLE_STRIDE] = u
    return b_grid, templates


def identify_ls(X, b_grid, templates):
    X = np.asarray(X, dtype=np.float64)
    y = X[:, :13] - PROBE_X0
    u_norm2 = np.sum(templates * templates, axis=1)
    dots = y @ templates.T
    s = np.clip(dots / u_norm2[None, :], 1.0 / M_BOUNDS[1], 1.0 / M_BOUNDS[0])
    obj = s * (s * u_norm2[None, :] - 2.0 * dots)
    best = np.argmin(obj, axis=1)
    idx = np.arange(X.shape[0])
    m_hat = 1.0 / s[idx, best]
    b_hat = b_grid[best]
    inv_k = (2.0 * X[:, 13] + 4.0 * X[:, 14]) / 20.0
    inv_k = np.clip(inv_k, 1.0 / K_BOUNDS[1], 1.0 / K_BOUNDS[0])
    k_hat = 1.0 / inv_k
    t_hat = np.clip(X[:, 15], T_BOUNDS[0], T_BOUNDS[1])
    return np.column_stack((m_hat, b_hat, k_hat, t_hat))


def predict_learned(model_data, X):
    try:
        pred = identify.predict(model_data, X)
    except (KeyError, TypeError):
        if isinstance(model_data, dict) and "model" in model_data:
            pred = identify.predict(model_data["model"], X)
        else:
            raise
    return np.asarray(pred, dtype=np.float64)


def sanitize_for_dynamics(P):
    Q = np.asarray(P, dtype=np.float64).copy()
    Q = np.nan_to_num(Q, nan=0.0, posinf=1e6, neginf=-1e6)
    Q[..., 0] = np.maximum(Q[..., 0], 1e-3)
    Q[..., 1] = np.maximum(Q[..., 1], 0.0)
    Q[..., 2] = np.maximum(Q[..., 2], 1.0)
    return Q


def param_mae_dict(P_est_flat, P_true_flat):
    err = np.mean(np.abs(P_est_flat - P_true_flat), axis=0)
    return {
        "m": round(float(err[0]), 4),
        "b": round(float(err[1]), 4),
        "k": round(float(err[2]), 2),
        "T": round(float(err[3]), 3),
    }


def score_method(P_true, P_est_flat, P_true_flat, goals, include_param_mae=True):
    n_pairs = goals.shape[0]
    P_est_pairs = P_est_flat.reshape(n_pairs, 2, 4)
    F = np.asarray(dynamics.choose(sanitize_for_dynamics(P_est_pairs), goals), dtype=np.float64)
    traj = np.asarray(dynamics.rollout(P_true, F), dtype=np.float64)
    disp_b = traj[:, -1, 3] - traj[:, 0, 3]
    err_mm = np.abs(disp_b - goals) * 1000.0
    metrics = {
        "mae_mm": round(float(np.mean(err_mm)), 3),
        "hit50_pct": round(float(np.mean(err_mm <= 50.0) * 100.0), 2),
        "p95_mm": round(float(np.percentile(err_mm, 95)), 3),
    }
    if include_param_mae:
        metrics["param_mae"] = param_mae_dict(P_est_flat, P_true_flat)
    return metrics, err_mm


def evaluate_suite(P_true_flat, X_flat, goals, model_data, b_grid, templates):
    P_true_flat = np.asarray(P_true_flat, dtype=np.float64)
    X_flat = np.asarray(X_flat, dtype=np.float64)
    goals = np.asarray(goals, dtype=np.float64)
    n_pairs = goals.shape[0]
    P_true = P_true_flat.reshape(n_pairs, 2, 4)

    P_learned_flat = predict_learned(model_data, X_flat)
    P_ls_flat = identify_ls(X_flat, b_grid, templates)
    P_prior_flat = np.broadcast_to(PRIOR_P, P_true_flat.shape).copy()

    candidates = [
        ("learned", P_learned_flat, True),
        ("analytical_ls", P_ls_flat, True),
        ("prior", P_prior_flat, True),
        ("oracle", P_true_flat, False),
    ]

    methods = {}
    errs = {}
    for name, P_est_flat, with_pmae in candidates:
        metrics, err_mm = score_method(P_true, P_est_flat, P_true_flat, goals, with_pmae)
        methods[name] = metrics
        errs[name] = err_mm

    vs_learned = {
        "ls_mae_gain_mm": round(float(np.mean(errs["learned"]) - np.mean(errs["analytical_ls"])), 3),
        "ls_hit50_gain_pct": round(
            float((np.mean(errs["analytical_ls"] <= 50.0) - np.mean(errs["learned"] <= 50.0)) * 100.0),
            2,
        ),
        "ls_beats_learned_pct": round(float(np.mean(errs["analytical_ls"] < errs["learned"]) * 100.0), 2),
        "learned_vs_prior_gain_mm": round(float(np.mean(errs["prior"]) - np.mean(errs["learned"])), 3),
        "ls_vs_prior_gain_mm": round(float(np.mean(errs["prior"]) - np.mean(errs["analytical_ls"])), 3),
    }

    mA = P_true[:, 0, 0]
    bB = P_true[:, 1, 1]
    k_min = np.minimum(P_true[:, 0, 2], P_true[:, 1, 2])
    slices = {
        "light_mA_lt_0.26": mA < 0.26,
        "heavy_mA_gt_0.55": mA > 0.55,
        "low_bB_lt_0.65": bB < 0.65,
        "high_k_min_gt_1600": k_min > 1600.0,
        "large_goal_gt_0.35": goals > 0.35,
        "worst_decile_learned": errs["learned"] >= np.quantile(errs["learned"], 0.90),
    }

    failure_regimes = {}
    for label, mask in slices.items():
        count = int(np.sum(mask))
        if count == 0:
            continue
        failure_regimes[label] = {
            "n": count,
            "learned_mae_mm": round(float(np.mean(errs["learned"][mask])), 3),
            "ls_mae_mm": round(float(np.mean(errs["analytical_ls"][mask])), 3),
            "prior_mae_mm": round(float(np.mean(errs["prior"][mask])), 3),
            "oracle_mae_mm": round(float(np.mean(errs["oracle"][mask])), 3),
        }

    return {
        "methods": methods,
        "vs_learned": vs_learned,
        "failure_regimes": failure_regimes,
    }


def main():
    with (BASE / "model.json").open("r", encoding="utf-8") as fh:
        model_data = json.load(fh)

    b_grid, templates = build_templates()

    P_eval, X_eval = sensors.sample(800, 82071)
    goals_eval = np.random.default_rng([82071, 1]).uniform(0.15, 0.45, 400)
    eval_report = evaluate_suite(P_eval, X_eval, goals_eval, model_data, b_grid, templates)

    P_stress, X_stress_raw = sensors.sample(400, 83927)
    rng_stress = np.random.default_rng(80333)
    goals_stress = rng_stress.uniform(0.15, 0.45, 200)
    X_stress = np.asarray(X_stress_raw, dtype=np.float64).copy()
    X_stress[:, :13] += rng_stress.normal(0.0, 0.003, size=(400, 13))
    X_stress[:, 13:15] += 0.00035
    stress_report = evaluate_suite(P_stress, X_stress, goals_stress, model_data, b_grid, templates)

    stress_report["degradation_from_eval"] = {
        "learned_delta_mae_mm": round(
            stress_report["methods"]["learned"]["mae_mm"] - eval_report["methods"]["learned"]["mae_mm"],
            3,
        ),
        "ls_delta_mae_mm": round(
            stress_report["methods"]["analytical_ls"]["mae_mm"]
            - eval_report["methods"]["analytical_ls"]["mae_mm"],
            3,
        ),
        "learned_delta_hit50_pct": round(
            stress_report["methods"]["learned"]["hit50_pct"] - eval_report["methods"]["learned"]["hit50_pct"],
            2,
        ),
        "ls_delta_hit50_pct": round(
            stress_report["methods"]["analytical_ls"]["hit50_pct"]
            - eval_report["methods"]["analytical_ls"]["hit50_pct"],
            2,
        ),
    }

    report = {
        "config": {
            "dt": DT,
            "b_grid": [B_BOUNDS[0], B_BOUNDS[1], B_STEP, B_COUNT],
            "prior_p": PRIOR_P.tolist(),
            "eval_pairs": 400,
            "eval_seed": 82071,
            "stress_pairs": 200,
            "stress_sample_seed": 83927,
            "stress_noise_seed": 80333,
            "stress_vision_sigma_m": 0.003,
            "stress_k_bias_m": 0.00035,
        },
        "eval_400": eval_report,
        "stress_200": stress_report,
    }

    text = json.dumps(report, indent=2)
    (BASE / "challenge.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

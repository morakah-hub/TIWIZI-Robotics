import numpy as np

import dynamics
import identify
import sensors

PRIOR_PUCK = np.array([0.405, 0.975, 1250.0, 35.0], dtype=np.float64)
GOAL_LOW = 0.15
GOAL_HIGH = 0.45
FORCE_LOW = 1.0
FORCE_HIGH = 8.0
HIT_TOL_MM = 50.0
NO_CONTACT_TOL_M = 1e-4
DEFAULT_EVAL_SEED = 82071
DEFAULT_EVAL_N = 400
BOOTSTRAP_SAMPLES = 2000


def _derangement(n, rng):
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    idx = np.arange(n, dtype=np.int64)
    for _ in range(64):
        perm = rng.permutation(n)
        if not np.any(perm == idx):
            return perm
    shift = int(rng.integers(1, n))
    return np.roll(idx, shift)


def _paired_bootstrap_ci(diff, rng, n_boot=BOOTSTRAP_SAMPLES, alpha=0.05):
    n = diff.shape[0]
    if n == 0:
        return [0.0, 0.0]
    chunk = max(1, min(n_boot, 2_000_000 // max(1, n)))
    means = np.empty(n_boot, dtype=np.float64)
    start = 0
    while start < n_boot:
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        means[start:end] = diff[idx].mean(axis=1)
        start = end
    low, high = np.percentile(means, [100.0 * (alpha * 0.5), 100.0 * (1.0 - alpha * 0.5)])
    return [float(low), float(high)]


def evaluate(model, seed=DEFAULT_EVAL_SEED, n=DEFAULT_EVAL_N):
    n = int(n)
    seed = int(seed)
    base_seed = seed & 0xFFFFFFFF

    p_flat, x_flat = sensors.sample(n * 2, seed)
    p_flat = np.asarray(p_flat, dtype=np.float64).reshape(n * 2, 4)
    x_flat = np.asarray(x_flat, dtype=np.float64).reshape(n * 2, 16)
    p_est_flat = np.asarray(identify.predict(model, x_flat), dtype=np.float64).reshape(n * 2, 4)

    param_abs_err = np.abs(p_est_flat - p_flat)
    mass_mae_g = float(np.mean(param_abs_err[:, 0]) * 1000.0)
    b_mae = float(np.mean(param_abs_err[:, 1]))
    k_mae = float(np.mean(param_abs_err[:, 2]))
    temp_mae = float(np.mean(param_abs_err[:, 3]))

    p_true = p_flat.reshape(n, 2, 4)
    p_est = p_est_flat.reshape(n, 2, 4)
    p_base = np.broadcast_to(PRIOR_PUCK, (n, 2, 4)).copy()

    rng_goal = np.random.default_rng([base_seed, 1])
    rng_force = np.random.default_rng([base_seed, 2])
    rng_boot = np.random.default_rng([base_seed, 3])
    rng_shuf = np.random.default_rng([base_seed, 4])

    goals = rng_goal.uniform(GOAL_LOW, GOAL_HIGH, size=n)

    f_adapt = np.asarray(dynamics.choose(p_est, goals), dtype=np.float64).reshape(n)
    f_base = np.asarray(dynamics.choose(p_base, goals), dtype=np.float64).reshape(n)
    f_oracle = np.asarray(dynamics.choose(p_true, goals), dtype=np.float64).reshape(n)

    perm = _derangement(n, rng_shuf)
    p_shuf = p_est[perm]
    f_shuf = np.asarray(dynamics.choose(p_shuf, goals), dtype=np.float64).reshape(n)

    traj_adapt = np.asarray(dynamics.rollout(p_true, f_adapt), dtype=np.float64)
    traj_base = np.asarray(dynamics.rollout(p_true, f_base), dtype=np.float64)
    traj_oracle = np.asarray(dynamics.rollout(p_true, f_oracle), dtype=np.float64)
    traj_shuf = np.asarray(dynamics.rollout(p_true, f_shuf), dtype=np.float64)

    disp_adapt = traj_adapt[:, -1, 3] - traj_adapt[:, 0, 3]
    disp_base = traj_base[:, -1, 3] - traj_base[:, 0, 3]
    disp_oracle = traj_oracle[:, -1, 3] - traj_oracle[:, 0, 3]
    disp_shuf = traj_shuf[:, -1, 3] - traj_shuf[:, 0, 3]

    err_adapt_mm = np.abs(disp_adapt - goals) * 1000.0
    err_base_mm = np.abs(disp_base - goals) * 1000.0
    err_oracle_mm = np.abs(disp_oracle - goals) * 1000.0
    err_shuf_mm = np.abs(disp_shuf - goals) * 1000.0

    adaptive_mae_mm = float(np.mean(err_adapt_mm))
    baseline_mae_mm = float(np.mean(err_base_mm))
    oracle_mae_mm = float(np.mean(err_oracle_mm))
    shuffled_mae_mm = float(np.mean(err_shuf_mm))
    adaptive_hit_pct = float(np.mean(err_adapt_mm <= HIT_TOL_MM) * 100.0)
    baseline_hit_pct = float(np.mean(err_base_mm <= HIT_TOL_MM) * 100.0)
    paired_gain_ci_mm = _paired_bootstrap_ci(err_base_mm - err_adapt_mm, rng_boot)
    no_contact_pct = float(np.mean(np.abs(disp_adapt) < NO_CONTACT_TOL_M) * 100.0)
    worst_error_mm = float(np.max(err_adapt_mm))

    f_forecast = rng_force.uniform(FORCE_LOW, FORCE_HIGH, size=n)
    traj_true_f = np.asarray(dynamics.rollout(p_true, f_forecast), dtype=np.float64)
    traj_est_f = np.asarray(dynamics.rollout(p_est, f_forecast), dtype=np.float64)
    traj_base_f = np.asarray(dynamics.rollout(p_base, f_forecast), dtype=np.float64)

    disp_true_f = traj_true_f[:, -1, 3] - traj_true_f[:, 0, 3]
    disp_est_f = traj_est_f[:, -1, 3] - traj_est_f[:, 0, 3]
    disp_base_f = traj_base_f[:, -1, 3] - traj_base_f[:, 0, 3]

    forecast_mae_mm = float(np.mean(np.abs(disp_est_f - disp_true_f)) * 1000.0)
    baseline_forecast_mae_mm = float(np.mean(np.abs(disp_base_f - disp_true_f)) * 1000.0)
    speed_mae = float(np.mean(np.abs(traj_est_f[:, :, 4] - traj_true_f[:, :, 4])))

    return {
        "n": int(n),
        "seed": int(seed),
        "mass_mae_g": mass_mae_g,
        "b_mae": b_mae,
        "k_mae": k_mae,
        "temp_mae": temp_mae,
        "adaptive_mae_mm": adaptive_mae_mm,
        "baseline_mae_mm": baseline_mae_mm,
        "adaptive_hit_pct": adaptive_hit_pct,
        "baseline_hit_pct": baseline_hit_pct,
        "paired_gain_ci_mm": paired_gain_ci_mm,
        "forecast_mae_mm": forecast_mae_mm,
        "baseline_forecast_mae_mm": baseline_forecast_mae_mm,
        "speed_mae": speed_mae,
        "no_contact_pct": no_contact_pct,
        "worst_error_mm": worst_error_mm,
        "oracle_mae_mm": oracle_mae_mm,
        "shuffled_mae_mm": shuffled_mae_mm,
    }

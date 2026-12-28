"""TIWIZI 3D calibration slide rig and supervised mass/friction learner.

Trains a multi-output ExtraTreesRegressor on a standardized 1D linear guide
probe (4 N horizontal push for 0.10 s, Coulomb friction with g = 9.81 m/s^2,
dt = 0.001 s semi-implicit Euler with static zero clamp, sampled every 0.025 s
from t = 0.00 s to 0.30 s with independent 0.00065 m Gaussian position noise).

Limitations:
- Isolated nonrotating 1D sliding fixture estimates translational mass and
  sliding friction only; rotational inertia, rolling/torsional resistance,
  restitution, and static-vs-kinetic friction differences are not observed.
- Separate from the 3D MuJoCo arena and simulation-only (no real hardware
  validation claims).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

MASS_RANGE = (0.10, 0.48)
FRICTION_RANGE = (0.12, 0.58)
PRIOR = [0.29, 0.35]

FORCE_N = 4.0
GRAVITY = 9.81
DT = 0.001
PUSH_TIME = 0.10
SAMPLE_DT = 0.025
N_SAMPLES = 13
STEPS_PER_SAMPLE = 25
PUSH_SAMPLES = 4
NOISE_STD = 0.00065

TRAIN_N = 24000
TEST_N = 1500
TRAIN_SEED = 104729
TEST_SEED = 104743

_T = np.arange(N_SAMPLES, dtype=np.float64) * SAMPLE_DT
_IS_PUSH = _T <= PUSH_TIME + 1e-9
_T_SQ = _T ** 2
_TAU = np.maximum(0.0, _T - PUSH_TIME)
_U_PUSH = 0.5 * _T_SQ[: PUSH_SAMPLES + 1]
_W_PUSH = _U_PUSH / np.dot(_U_PUSH, _U_PUSH)

_PHI_FULL = np.column_stack(
    [
        np.where(_IS_PUSH, 0.5 * _T_SQ, 0.5 * (PUSH_TIME ** 2) + PUSH_TIME * _TAU),
        -0.5 * (_TAU ** 2),
    ]
)
_PINV_FULL = np.linalg.pinv(_PHI_FULL)


def _simulate_rig(
    masses: np.ndarray,
    frictions: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n = masses.shape[0]
    x = np.zeros(n, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    out = np.empty((n, N_SAMPLES), dtype=np.float64)
    out[:, 0] = 0.0
    a_push = FORCE_N / masses - frictions * GRAVITY
    a_coast = -frictions * GRAVITY
    for sample_idx in range(1, N_SAMPLES):
        acc = a_push if sample_idx <= PUSH_SAMPLES else a_coast
        for _ in range(STEPS_PER_SAMPLE):
            v = np.maximum(0.0, v + acc * DT)
            x += v * DT
        out[:, sample_idx] = x
    out += rng.normal(0.0, NOISE_STD, size=out.shape)
    return out


def _predict_piecewise(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    a_c = a[:, None]
    d_c = d[:, None]
    tau_stop = np.clip(a_c * PUSH_TIME / np.maximum(d_c, 1e-3), 1e-4, 10.0)
    tau_eff = np.minimum(_TAU[None, :], tau_stop)
    x_push = 0.5 * a_c * _T_SQ[None, :]
    x_coast = (
        0.5 * a_c * (PUSH_TIME ** 2)
        + a_c * PUSH_TIME * tau_eff
        - 0.5 * d_c * (tau_eff ** 2)
    )
    return np.where(_IS_PUSH[None, :], x_push, x_coast)


def _extract_features(observations: np.ndarray) -> np.ndarray:
    x = np.asarray(observations, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]

    slopes = np.diff(x, axis=1) / SAMPLE_DT
    coast_slopes = slopes[:, PUSH_SAMPLES:]
    coast_decel_adj = -np.diff(coast_slopes, axis=1) / SAMPLE_DT

    d_early = -(coast_slopes[:, 2] - coast_slopes[:, 0]) / (2.0 * SAMPLE_DT)
    d_mid = -(coast_slopes[:, 4] - coast_slopes[:, 0]) / (4.0 * SAMPLE_DT)
    d_late = -(coast_slopes[:, 6] - coast_slopes[:, 0]) / (6.0 * SAMPLE_DT)
    d_span = -(coast_slopes[:, 7] - coast_slopes[:, 0]) / (7.0 * SAMPLE_DT)

    a_push_ols = x[:, : PUSH_SAMPLES + 1] @ _W_PUSH
    x_cut_ols = 0.5 * a_push_ols * (PUSH_TIME ** 2)
    v_cut_ols = a_push_ols * PUSH_TIME

    v_coast_init = 0.5 * (coast_slopes[:, 0] + coast_slopes[:, 1])
    x_tail = np.mean(x[:, 10:], axis=1)
    x_coast_dist = np.maximum(x[:, -1] - x[:, PUSH_SAMPLES], 1e-5)
    coast_ratio = x_coast_dist / np.maximum(x[:, PUSH_SAMPLES], 1e-5)
    d_stop = (np.maximum(v_cut_ols, 0.05) ** 2) / (
        2.0 * np.maximum(x_tail - x_cut_ols, 1e-4)
    )

    ab_full = x @ _PINV_FULL.T
    a0 = np.clip(a_push_ols, 1.0, 50.0)
    cand_a = (np.clip(ab_full[:, 0], 1.0, 50.0), a0, a0)
    cand_d = (
        np.clip(ab_full[:, 1], 0.5, 10.0),
        np.clip(d_stop, 0.5, 10.0),
        np.full_like(a0, 3.5),
    )

    best_a = cand_a[0].copy()
    best_d = cand_d[0].copy()
    best_sse = np.sum((x - _predict_piecewise(best_a, best_d)) ** 2, axis=1)
    for ca, cd in zip(cand_a[1:], cand_d[1:]):
        sse = np.sum((x - _predict_piecewise(ca, cd)) ** 2, axis=1)
        better = sse < best_sse
        best_a = np.where(better, ca, best_a)
        best_d = np.where(better, cd, best_d)
        best_sse = np.where(better, sse, best_sse)

    a_gn, d_gn = best_a, best_d
    for _ in range(5):
        a_c = a_gn[:, None]
        d_c = d_gn[:, None]
        tau_stop = np.clip(a_c * PUSH_TIME / np.maximum(d_c, 1e-3), 1e-4, 10.0)
        tau_eff = np.minimum(_TAU[None, :], tau_stop)
        x_hat = np.where(
            _IS_PUSH[None, :],
            0.5 * a_c * _T_SQ[None, :],
            0.5 * a_c * (PUSH_TIME ** 2)
            + a_c * PUSH_TIME * tau_eff
            - 0.5 * d_c * (tau_eff ** 2),
        )
        res = x - x_hat
        j_a = np.where(
            _IS_PUSH[None, :],
            0.5 * _T_SQ[None, :],
            0.5 * (PUSH_TIME ** 2) + PUSH_TIME * tau_eff,
        )
        j_d = -0.5 * (tau_eff ** 2)
        h11 = np.sum(j_a * j_a, axis=1) + 1e-11
        h12 = np.sum(j_a * j_d, axis=1)
        h22 = np.sum(j_d * j_d, axis=1) + 1e-11
        g1 = np.sum(j_a * res, axis=1)
        g2 = np.sum(j_d * res, axis=1)
        det = np.maximum(h11 * h22 - h12 * h12, 1e-18)
        da = np.clip((h22 * g1 - h12 * g2) / det, -5.0, 5.0)
        dd = np.clip((-h12 * g1 + h11 * g2) / det, -3.0, 3.0)
        a_gn = np.clip(a_gn + da, 0.5, 60.0)
        d_gn = np.clip(d_gn + dd, 0.2, 15.0)

    gn_rmse = np.sqrt(np.mean((x - _predict_piecewise(a_gn, d_gn)) ** 2, axis=1))
    mu_gn = np.clip(d_gn / GRAVITY, 0.05, 1.0)
    m_gn = np.clip(FORCE_N / np.maximum(a_gn + d_gn, 1.0), 0.05, 1.0)
    t_stop_gn = PUSH_TIME + np.clip(
        PUSH_TIME * a_gn / np.maximum(d_gn, 0.2), 0.0, 2.0
    )
    mu_stop = np.clip(d_stop / GRAVITY, 0.05, 1.0)
    mu_mid = np.clip(d_mid / GRAVITY, 0.05, 1.0)

    engineered = np.column_stack(
        [
            a_push_ols,
            v_cut_ols,
            v_coast_init,
            d_early,
            d_mid,
            d_late,
            d_span,
            x_tail,
            x_coast_dist,
            coast_ratio,
            mu_stop,
            mu_mid,
            a_gn,
            d_gn,
            mu_gn,
            m_gn,
            t_stop_gn,
            gn_rmse,
        ]
    )
    return np.hstack([x, slopes, coast_decel_adj, engineered])


def _sample_dataset(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    masses = rng.uniform(MASS_RANGE[0], MASS_RANGE[1], size=n)
    frictions = rng.uniform(FRICTION_RANGE[0], FRICTION_RANGE[1], size=n)
    obs = _simulate_rig(masses, frictions, rng)
    targets = np.column_stack([masses, frictions])
    return obs, targets


def measure(p, seed) -> list[float]:
    mass = np.array([float(p[0])], dtype=np.float64)
    friction = np.array([float(p[1])], dtype=np.float64)
    rng = np.random.default_rng(seed)
    obs = _simulate_rig(mass, friction, rng)[0]
    return [float(val) for val in obs]


def fit() -> tuple[ExtraTreesRegressor, dict]:
    x_train_obs, y_train = _sample_dataset(TRAIN_N, TRAIN_SEED)
    x_test_obs, y_test = _sample_dataset(TEST_N, TEST_SEED)

    x_train = _extract_features(x_train_obs)
    x_test = _extract_features(x_test_obs)

    model = ExtraTreesRegressor(
        n_estimators=36,
        min_samples_leaf=3,
        n_jobs=4,
        random_state=TRAIN_SEED,
    )
    model.fit(x_train, y_train)
    model.set_params(n_jobs=1)

    preds = model.predict(x_test)
    holdout_mass_g = float(np.mean(np.abs(preds[:, 0] - y_test[:, 0])) * 1000.0)
    holdout_friction = float(np.mean(np.abs(preds[:, 1] - y_test[:, 1])))
    metrics = {
        "trainN": int(TRAIN_N),
        "holdoutMassG": holdout_mass_g,
        "holdoutFriction": holdout_friction,
    }
    return model, metrics


def infer(model: ExtraTreesRegressor, observations) -> list[float]:
    feat = _extract_features(np.asarray(observations, dtype=np.float64))
    pred = model.predict(feat)[0]
    mass = float(np.clip(pred[0], MASS_RANGE[0], MASS_RANGE[1]))
    friction = float(np.clip(pred[1], FRICTION_RANGE[0], FRICTION_RANGE[1]))
    return [mass, friction]


if __name__ == "__main__":
    reg, stats = fit()
    print(
        f"trainN={stats['trainN']} "
        f"holdoutMassG={stats['holdoutMassG']:.3f}g "
        f"holdoutFriction={stats['holdoutFriction']:.4f}"
    )
    probes = [[0.14, 0.16], PRIOR, [0.45, 0.55]]
    for idx, truth in enumerate(probes):
        obs = measure(truth, seed=9000 + idx)
        est = infer(reg, obs)
        assert len(obs) == N_SAMPLES and all(type(v) is float for v in obs)
        assert len(est) == 2 and all(type(v) is float for v in est)
        print(
            f"probe={idx} truth=[{truth[0]:.3f}, {truth[1]:.3f}] "
            f"est=[{est[0]:.3f}, {est[1]:.3f}]"
        )

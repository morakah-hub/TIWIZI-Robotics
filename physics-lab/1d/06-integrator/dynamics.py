import time
import numpy as np

DT = 0.005
TOTAL_STEPS = 400
FORCE_STEPS = 24
SAMPLE_STRIDE = 10
NUM_SAMPLES = TOTAL_STEPS // SAMPLE_STRIDE + 1
X_A0 = 0.18
X_B0 = 0.62
RADIUS = 0.055
CONTACT_DIST = 0.11
K_REF = 2200.0
CANDIDATE_FORCES = np.arange(10, 81, dtype=np.float64) / 10.0
SAMPLE_TIMES = np.round(
    np.arange(NUM_SAMPLES, dtype=np.float64) * (SAMPLE_STRIDE * DT), 6
)


def _validate_pairs(P):
    arr = np.asarray(P, dtype=np.float64)
    if arr.ndim == 2 and arr.shape == (2, 4):
        return arr[None, :, :], True
    if arr.ndim == 3 and arr.shape[1:] == (2, 4):
        return arr, False
    raise ValueError(f"P must have shape (N, 2, 4) or (2, 4), got {arr.shape}")


def _validate_vector(vec, n, name):
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == n:
        return np.ascontiguousarray(arr, dtype=np.float64)
    raise ValueError(f"{name} must have shape ({n},) or scalar, got {arr.shape}")


def _restitution(kA, kB):
    k_min = np.minimum(kA, kB)
    return 0.35 + 0.5 * np.sqrt(np.maximum(k_min, 0.0) / K_REF)


def rollout(P, F):
    P_arr, single = _validate_pairs(P)
    n = P_arr.shape[0]
    F_arr = _validate_vector(F, n, "F")

    out = np.empty((n, NUM_SAMPLES, 5), dtype=np.float64)
    if n == 0:
        return out

    mA = np.ascontiguousarray(P_arr[:, 0, 0])
    bA = np.ascontiguousarray(P_arr[:, 0, 1])
    kA = np.ascontiguousarray(P_arr[:, 0, 2])
    mB = np.ascontiguousarray(P_arr[:, 1, 0])
    bB = np.ascontiguousarray(P_arr[:, 1, 1])
    kB = np.ascontiguousarray(P_arr[:, 1, 2])

    e = _restitution(kA, kB)
    f_over_mA = F_arr / mA

    xA = np.full(n, X_A0, dtype=np.float64)
    vA = np.zeros(n, dtype=np.float64)
    xB = np.full(n, X_B0, dtype=np.float64)
    vB = np.zeros(n, dtype=np.float64)

    out[:, 0, 0] = 0.0
    out[:, 0, 1] = xA
    out[:, 0, 2] = vA
    out[:, 0, 3] = xB
    out[:, 0, 4] = vB

    for step in range(1, TOTAL_STEPS + 1):
        if step <= FORCE_STEPS:
            vA += DT * (f_over_mA - bA * vA)
        else:
            vA += DT * (-bA * vA)
        vB += DT * (-bB * vB)

        xA += DT * vA
        xB += DT * vB

        gap = xB - xA
        hit = (gap <= CONTACT_DIST) & (vA > vB)
        if np.any(hit):
            idx = np.flatnonzero(hit)
            mA_h = mA[idx]
            mB_h = mB[idx]
            J = (1.0 + e[idx]) * (vA[idx] - vB[idx]) / (1.0 / mA_h + 1.0 / mB_h)
            vA[idx] -= J / mA_h
            vB[idx] += J / mB_h
            half_pen = 0.5 * (CONTACT_DIST - gap[idx])
            xA[idx] -= half_pen
            xB[idx] += half_pen

        if step % SAMPLE_STRIDE == 0:
            row = step // SAMPLE_STRIDE
            out[:, row, 0] = SAMPLE_TIMES[row]
            out[:, row, 1] = xA
            out[:, row, 2] = vA
            out[:, row, 3] = xB
            out[:, row, 4] = vB

    return out[0] if single else out


def _terminal_xB_grid(P_batch, forces):
    b_size = P_batch.shape[0]
    m_size = forces.shape[0]

    mA = np.ascontiguousarray(P_batch[:, 0, 0])
    bA = np.ascontiguousarray(P_batch[:, 0, 1])
    kA = np.ascontiguousarray(P_batch[:, 0, 2])
    mB = np.ascontiguousarray(P_batch[:, 1, 0])
    bB = np.ascontiguousarray(P_batch[:, 1, 1])
    kB = np.ascontiguousarray(P_batch[:, 1, 2])

    e = _restitution(kA, kB)

    bA_col = bA[:, None]
    neg_bA_col = -bA_col
    neg_bB_col = -bB[:, None]
    f_over_mA = forces[None, :] / mA[:, None]

    xA = np.full((b_size, m_size), X_A0, dtype=np.float64)
    vA = np.zeros((b_size, m_size), dtype=np.float64)
    xB = np.full((b_size, m_size), X_B0, dtype=np.float64)
    vB = np.zeros((b_size, m_size), dtype=np.float64)

    tmp = np.empty((b_size, m_size), dtype=np.float64)
    mask1 = np.empty((b_size, m_size), dtype=np.bool_)
    mask2 = np.empty((b_size, m_size), dtype=np.bool_)

    for step in range(1, TOTAL_STEPS + 1):
        if step <= FORCE_STEPS:
            np.multiply(bA_col, vA, out=tmp)
            np.subtract(f_over_mA, tmp, out=tmp)
            np.multiply(tmp, DT, out=tmp)
            np.add(vA, tmp, out=vA)
        else:
            np.multiply(neg_bA_col, vA, out=tmp)
            np.multiply(tmp, DT, out=tmp)
            np.add(vA, tmp, out=vA)

        np.multiply(neg_bB_col, vB, out=tmp)
        np.multiply(tmp, DT, out=tmp)
        np.add(vB, tmp, out=vB)

        np.multiply(vA, DT, out=tmp)
        np.add(xA, tmp, out=xA)
        np.multiply(vB, DT, out=tmp)
        np.add(xB, tmp, out=xB)

        np.subtract(xB, xA, out=tmp)
        np.less_equal(tmp, CONTACT_DIST, out=mask1)
        if mask1.any():
            np.greater(vA, vB, out=mask2)
            np.bitwise_and(mask1, mask2, out=mask1)
            if mask1.any():
                rows, cols = np.nonzero(mask1)
                mA_h = mA[rows]
                mB_h = mB[rows]
                J = (
                    (1.0 + e[rows])
                    * (vA[rows, cols] - vB[rows, cols])
                    / (1.0 / mA_h + 1.0 / mB_h)
                )
                vA[rows, cols] -= J / mA_h
                vB[rows, cols] += J / mB_h
                half_pen = 0.5 * (CONTACT_DIST - tmp[rows, cols])
                xA[rows, cols] -= half_pen
                xB[rows, cols] += half_pen

    return xB


def choose(P, goal):
    P_arr, single = _validate_pairs(P)
    n = P_arr.shape[0]
    goal_arr = _validate_vector(goal, n, "goal")

    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    batch_size = 512
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xB_final = _terminal_xB_grid(P_arr[start:end], CANDIDATE_FORCES)
        disp_B = xB_final - X_B0
        err = np.abs(disp_B - goal_arr[start:end, None])
        best_idx = np.argmin(err, axis=1)
        out[start:end] = CANDIDATE_FORCES[best_idx]

    return float(out[0]) if single else out


def _test_momentum_at_impact():
    mA, kA = 0.25, 900.0
    mB, kB = 0.50, 1600.0
    P_nodrag = np.array([[[mA, 0.0, kA, 25.0], [mB, 0.0, kB, 40.0]]])
    traj = rollout(P_nodrag, np.array([3.0]))[0]

    vA_pre, vB_pre = traj[3, 2], traj[3, 4]
    vA_post, vB_post = traj[10, 2], traj[10, 4]
    assert vA_pre > 0.0 and vB_pre == 0.0
    assert vB_post > 0.0

    p_pre = mA * vA_pre + mB * vB_pre
    p_post = mA * vA_post + mB * vB_post
    assert np.isclose(p_pre, p_post, rtol=0.0, atol=1e-12)

    e_expected = 0.35 + 0.5 * np.sqrt(min(kA, kB) / K_REF)
    e_actual = (vB_post - vA_post) / (vA_pre - vB_pre)
    assert np.isclose(e_actual, e_expected, rtol=0.0, atol=1e-12)

    ke_pre = 0.5 * mA * vA_pre**2 + 0.5 * mB * vB_pre**2
    ke_post = 0.5 * mA * vA_post**2 + 0.5 * mB * vB_post**2
    assert ke_post < ke_pre

    mA_d, bA_d, kA_d = 0.30, 0.80, 700.0
    mB_d, bB_d, kB_d = 0.45, 1.10, 1500.0
    F_d = 5.0
    e_d = 0.35 + 0.5 * np.sqrt(min(kA_d, kB_d) / K_REF)
    xA, vA, xB, vB = X_A0, 0.0, X_B0, 0.0
    hits = 0
    for step in range(1, TOTAL_STEPS + 1):
        vA += DT * ((F_d / mA_d if step <= FORCE_STEPS else 0.0) - bA_d * vA)
        vB += DT * (-bB_d * vB)
        xA += DT * vA
        xB += DT * vB
        if xB - xA <= CONTACT_DIST and vA > vB:
            hits += 1
            p_before = mA_d * vA + mB_d * vB
            rel_before = vA - vB
            J = (1.0 + e_d) * rel_before / (1.0 / mA_d + 1.0 / mB_d)
            vA -= J / mA_d
            vB += J / mB_d
            half_pen = 0.5 * (CONTACT_DIST - (xB - xA))
            xA -= half_pen
            xB += half_pen
            p_after = mA_d * vA + mB_d * vB
            assert np.isclose(p_before, p_after, rtol=0.0, atol=1e-12)
            assert np.isclose((vB - vA) / rel_before, e_d, rtol=0.0, atol=1e-12)
            assert np.isclose(xB - xA, CONTACT_DIST, rtol=0.0, atol=1e-12)

    assert hits >= 1
    P_drag = np.array([[[mA_d, bA_d, kA_d, 22.0], [mB_d, bB_d, kB_d, 38.0]]])
    traj_d = rollout(P_drag, np.array([F_d]))[0]
    assert np.allclose(traj_d[-1, 1:], [xA, vA, xB, vB], rtol=0.0, atol=1e-12)


def _test_intuitive_checks():
    mid = np.array([0.405, 0.975, 1250.0, 35.0])
    P_mid = np.array([[mid, mid]])

    traj = rollout(P_mid, np.array([4.0]))
    assert traj.shape == (1, 41, 5)
    assert np.allclose(traj[0, 0], [0.0, X_A0, 0.0, X_B0, 0.0], atol=1e-12)
    assert np.isclose(traj[0, -1, 0], 2.0, atol=1e-12)

    traj0 = rollout(P_mid, np.array([0.0]))[0]
    assert np.allclose(traj0[:, 1], X_A0, atol=1e-12)
    assert np.allclose(traj0[:, 2], 0.0, atol=1e-12)
    assert np.allclose(traj0[:, 3], X_B0, atol=1e-12)
    assert np.allclose(traj0[:, 4], 0.0, atol=1e-12)

    forces = np.array([1.0, 2.0, 4.0, 6.0, 8.0])
    disp_f = rollout(np.repeat(P_mid, len(forces), axis=0), forces)[:, -1, 3] - X_B0
    assert np.all(np.diff(disp_f) >= -1e-12)
    assert disp_f[-1] > disp_f[0]

    P_drag_cmp = np.array(
        [
            [[0.35, 0.80, 1200.0, 30.0], [0.40, 0.50, 1200.0, 30.0]],
            [[0.35, 0.80, 1200.0, 30.0], [0.40, 1.40, 1200.0, 30.0]],
        ]
    )
    disp_drag = rollout(P_drag_cmp, np.array([5.0, 5.0]))[:, -1, 3] - X_B0
    assert disp_drag[0] > disp_drag[1]

    P_k_cmp = np.array(
        [
            [[0.35, 0.80, 350.0, 30.0], [0.40, 0.80, 350.0, 30.0]],
            [[0.35, 0.80, 2100.0, 30.0], [0.40, 0.80, 2100.0, 30.0]],
        ]
    )
    disp_k = rollout(P_k_cmp, np.array([5.0, 5.0]))[:, -1, 3] - X_B0
    assert disp_k[1] > disp_k[0]

    P_mass_cmp = np.array(
        [
            [[0.35, 0.80, 1200.0, 30.0], [0.20, 0.80, 1200.0, 30.0]],
            [[0.35, 0.80, 1200.0, 30.0], [0.60, 0.80, 1200.0, 30.0]],
        ]
    )
    disp_mass = rollout(P_mass_cmp, np.array([5.0, 5.0]))[:, -1, 3] - X_B0
    assert disp_mass[0] > disp_mass[1]

    P_cold = np.array([[[0.35, 0.85, 1200.0, 18.0], [0.40, 0.90, 1400.0, 18.0]]])
    P_hot = np.array([[[0.35, 0.85, 1200.0, 52.0], [0.40, 0.90, 1400.0, 52.0]]])
    assert np.array_equal(
        rollout(P_cold, np.array([4.5])), rollout(P_hot, np.array([4.5]))
    )
    assert np.array_equal(
        choose(P_cold, np.array([0.5])), choose(P_hot, np.array([0.5]))
    )

    rng = np.random.default_rng(42)

    def sample_pairs(count):
        p = np.empty((count, 2, 4), dtype=np.float64)
        p[:, :, 0] = rng.uniform(0.16, 0.65, size=(count, 2))
        p[:, :, 1] = rng.uniform(0.45, 1.50, size=(count, 2))
        p[:, :, 2] = rng.uniform(300.0, 2200.0, size=(count, 2))
        p[:, :, 3] = rng.uniform(18.0, 52.0, size=(count, 2))
        return p

    P_rand = sample_pairs(100)
    F_rand = rng.uniform(1.0, 8.0, size=100)
    traj_rand = rollout(P_rand, F_rand)
    assert np.all(traj_rand[:, :, 3] - traj_rand[:, :, 1] >= CONTACT_DIST - 1e-12)

    P_check = sample_pairs(20)
    goals_check = rng.uniform(0.05, 1.0, size=20)
    xB_grid = _terminal_xB_grid(P_check, CANDIDATE_FORCES)
    P_rep = np.repeat(P_check, len(CANDIDATE_FORCES), axis=0)
    F_rep = np.tile(CANDIDATE_FORCES, 20)
    xB_full = rollout(P_rep, F_rep)[:, -1, 3].reshape(20, len(CANDIDATE_FORCES))
    assert np.allclose(xB_grid, xB_full, rtol=0.0, atol=1e-12)

    expected_F = CANDIDATE_FORCES[
        np.argmin(np.abs((xB_full - X_B0) - goals_check[:, None]), axis=1)
    ]
    chosen_F = choose(P_check, goals_check)
    assert np.array_equal(chosen_F, expected_F)

    P_400 = sample_pairs(400)
    goals_400 = rng.uniform(0.05, 1.2, size=400)
    t0 = time.perf_counter()
    f_400 = choose(P_400, goals_400)
    elapsed = time.perf_counter() - t0
    f_400_repeat = choose(P_400, goals_400)
    assert f_400.shape == (400,)
    assert np.array_equal(f_400, f_400_repeat)
    assert np.all(np.isin(f_400, CANDIDATE_FORCES))
    print(f"choose(400 x 71) completed in {elapsed:.3f}s")


if __name__ == "__main__":
    _test_momentum_at_impact()
    _test_intuitive_checks()
    print("All dynamics tests passed.")

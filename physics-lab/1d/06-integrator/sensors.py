"""Synthetic sensor and calibration probe simulator for TIWIZI adaptive physics lab."""

import numpy as np

MASS_RANGE = (0.16, 0.65)
DRAG_RANGE = (0.45, 1.50)
STIFFNESS_RANGE = (300.0, 2200.0)
TEMP_RANGE = (18.0, 52.0)

DT = 0.005
PROBE_X0 = 0.1
PROBE_FORCE = 1.6
PROBE_PULSE_STEPS = 20
PROBE_SAMPLE_STRIDE = 10
PROBE_NUM_SAMPLES = 13
PROBE_TOTAL_STEPS = (PROBE_NUM_SAMPLES - 1) * PROBE_SAMPLE_STRIDE

CAM_WIDTH = 640
CAM_HEIGHT = 48
CAM_SPAN_M = 1.0
CAM_PX_PER_M = CAM_WIDTH / CAM_SPAN_M
CAM_CENTER_Y_PX = 0.5 * CAM_HEIGHT
DISK_RADIUS_PX = 12.0
DISK_RADIUS_SQ = DISK_RADIUS_PX * DISK_RADIUS_PX
JITTER_STD_PX = 0.6

COMPRESSION_LOADS = (2.0, 4.0)
COMPRESSION_NOISE_M = 0.0001
TEMP_NOISE_C = 0.35

DEFAULT_BATCH_SIZE = 256
_WINDOW_HALF = int(np.ceil(DISK_RADIUS_PX)) + 1
_WINDOW_OFFSETS = np.arange(-_WINDOW_HALF, _WINDOW_HALF + 1, dtype=np.int32)


def _simulate_probe(m, b):
    """Integrate 1D calibration probe trajectories for a batch of pucks."""
    n = m.shape[0]
    positions = np.empty((n, PROBE_NUM_SAMPLES), dtype=np.float64)
    x = np.full(n, PROBE_X0, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    positions[:, 0] = x
    pulse_accel = PROBE_FORCE / m

    for step in range(1, PROBE_TOTAL_STEPS + 1):
        if step <= PROBE_PULSE_STEPS:
            v += DT * (pulse_accel - b * v)
        else:
            v += DT * (-b * v)
        x += DT * v
        if step % PROBE_SAMPLE_STRIDE == 0:
            positions[:, step // PROBE_SAMPLE_STRIDE] = x

    return positions


def _rasterize_centroids(cx, cy):
    """Rasterize circular disk masks on a 640x48 grid and return x-centroids in meters."""
    shape = cx.shape
    cx_flat = np.asarray(cx, dtype=np.float64).reshape(-1)
    cy_flat = np.asarray(cy, dtype=np.float64).reshape(-1)

    ix = np.floor(cx_flat).astype(np.int32)[:, None] + _WINDOW_OFFSETS[None, :]
    iy = np.floor(cy_flat).astype(np.int32)[:, None] + _WINDOW_OFFSETS[None, :]

    ux = ix.astype(np.float64) + 0.5
    uy = iy.astype(np.float64) + 0.5

    dx2 = (ux - cx_flat[:, None]) ** 2
    dy2 = (uy - cy_flat[:, None]) ** 2

    in_x = (ix >= 0) & (ix < CAM_WIDTH)
    in_y = (iy >= 0) & (iy < CAM_HEIGHT)

    mask = (dy2[:, :, None] + dx2[:, None, :]) <= DISK_RADIUS_SQ
    mask &= in_y[:, :, None]
    mask &= in_x[:, None, :]

    col_counts = mask.sum(axis=1, dtype=np.int32)
    total_pixels = col_counts.sum(axis=1)
    sum_u = (col_counts * ux).sum(axis=1)

    centroid_u = np.where(total_pixels > 0, sum_u / np.maximum(total_pixels, 1), cx_flat)
    return (centroid_u / CAM_PX_PER_M).reshape(shape)


def _camera_measure(true_x, rng):
    """Apply pre-raster Gaussian jitter and measure disk centroid positions in meters."""
    cx = true_x * CAM_PX_PER_M + rng.normal(0.0, JITTER_STD_PX, size=true_x.shape)
    cy = CAM_CENTER_Y_PX + rng.normal(0.0, JITTER_STD_PX, size=true_x.shape)
    return _rasterize_centroids(cx, cy)


def _observe_batch(m, b, k, t, rng):
    """Generate the 16 raw sensor features for one batch of pucks."""
    bs = m.shape[0]
    x_obs = np.empty((bs, 16), dtype=np.float64)

    true_pos = _simulate_probe(m, b)
    x_obs[:, :PROBE_NUM_SAMPLES] = _camera_measure(true_pos, rng)

    x_obs[:, 13] = (COMPRESSION_LOADS[0] / k) + rng.normal(0.0, COMPRESSION_NOISE_M, size=bs)
    x_obs[:, 14] = (COMPRESSION_LOADS[1] / k) + rng.normal(0.0, COMPRESSION_NOISE_M, size=bs)
    x_obs[:, 15] = t + rng.normal(0.0, TEMP_NOISE_C, size=bs)
    return x_obs


def observe(P, seed=0):
    """Simulate 16-feature probe observations for given puck parameters P [n, 4]."""
    params = np.asarray(P, dtype=np.float64)
    if params.ndim != 2 or params.shape[1] != 4:
        raise ValueError("P must have shape (n, 4)")
    n = params.shape[0]
    X = np.empty((n, 16), dtype=np.float64)
    if n == 0:
        return X

    rng = np.random.default_rng(seed)
    for start in range(0, n, DEFAULT_BATCH_SIZE):
        end = min(start + DEFAULT_BATCH_SIZE, n)
        p_batch = params[start:end]
        X[start:end] = _observe_batch(
            p_batch[:, 0], p_batch[:, 1], p_batch[:, 2], p_batch[:, 3], rng
        )
    return X


def sample(n, seed=0):
    """Sample n pucks uniformly and return (P [n, 4], X [n, 16]) float64 matrices."""
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")

    P = np.empty((n, 4), dtype=np.float64)
    X = np.empty((n, 16), dtype=np.float64)
    if n == 0:
        return P, X

    rng = np.random.default_rng(seed)
    for start in range(0, n, DEFAULT_BATCH_SIZE):
        end = min(start + DEFAULT_BATCH_SIZE, n)
        bs = end - start

        m = rng.uniform(MASS_RANGE[0], MASS_RANGE[1], size=bs)
        b = rng.uniform(DRAG_RANGE[0], DRAG_RANGE[1], size=bs)
        k = rng.uniform(STIFFNESS_RANGE[0], STIFFNESS_RANGE[1], size=bs)
        t = rng.uniform(TEMP_RANGE[0], TEMP_RANGE[1], size=bs)

        P[start:end, 0] = m
        P[start:end, 1] = b
        P[start:end, 2] = k
        P[start:end, 3] = t

        X[start:end] = _observe_batch(m, b, k, t, rng)

    return P, X


def _run_self_tests():
    import time
    import tracemalloc

    # 1. Empty input check
    p0, x0 = sample(0, 7)
    assert p0.shape == (0, 4) and x0.shape == (0, 16)
    assert p0.dtype == np.float64 and x0.dtype == np.float64

    # 2. Determinism check (explicit and default seed)
    p1, x1 = sample(64, 42)
    p2, x2 = sample(64, 42)
    p3, x3 = sample(64, 43)
    assert np.array_equal(p1, p2) and np.array_equal(x1, x2)
    assert not np.array_equal(p1, p3)
    pd1, xd1 = sample(32)
    pd2, xd2 = sample(32)
    assert np.array_equal(pd1, pd2) and np.array_equal(xd1, xd2)

    # 3. Probe dynamics verification against scalar reference loop
    corners = np.array([[0.16, 0.45], [0.65, 1.50], [0.40, 1.00]], dtype=np.float64)
    vec_pos = _simulate_probe(corners[:, 0], corners[:, 1])
    for idx, (m_val, b_val) in enumerate(corners):
        x_s = PROBE_X0
        v_s = 0.0
        ref = [x_s]
        for step in range(1, PROBE_TOTAL_STEPS + 1):
            f_val = PROBE_FORCE if step <= PROBE_PULSE_STEPS else 0.0
            v_s += DT * (f_val / m_val - b_val * v_s)
            x_s += DT * v_s
            if step % PROBE_SAMPLE_STRIDE == 0:
                ref.append(x_s)
        assert np.max(np.abs(vec_pos[idx] - np.array(ref))) < 1e-15
    assert np.all(vec_pos[:, 0] == PROBE_X0)
    assert np.all(np.diff(vec_pos, axis=1) > 0.0)
    assert vec_pos.min() >= 0.10 and vec_pos.max() < 0.65

    # 4. Exact equivalence with full 640x48 frame rasterization and no border clipping
    rng = np.random.default_rng(999)
    cx_test = rng.uniform(50.0, 450.0, size=24)
    cy_test = CAM_CENTER_Y_PX + rng.normal(0.0, JITTER_STD_PX, size=24)
    fast_centroids = _rasterize_centroids(cx_test, cy_test)
    gx = np.arange(CAM_WIDTH, dtype=np.float64) + 0.5
    gy = np.arange(CAM_HEIGHT, dtype=np.float64) + 0.5
    gx_grid = np.broadcast_to(gx[None, :], (CAM_HEIGHT, CAM_WIDTH))
    ref_centroids = np.empty_like(fast_centroids)
    for i in range(cx_test.shape[0]):
        full_mask = ((gx[None, :] - cx_test[i]) ** 2 + (gy[:, None] - cy_test[i]) ** 2) <= DISK_RADIUS_SQ
        assert not (
            full_mask[0, :].any()
            or full_mask[-1, :].any()
            or full_mask[:, 0].any()
            or full_mask[:, -1].any()
        )
        assert 440 <= int(full_mask.sum()) <= 465
        ref_centroids[i] = gx_grid[full_mask].mean() / CAM_PX_PER_M
    assert np.max(np.abs(fast_centroids - ref_centroids)) < 1e-14

    # 5. Large-scale 20000 sample memory, timing, bounds, and noise statistics
    tracemalloc.start()
    t0 = time.perf_counter()
    P, X = sample(20000, seed=123)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert P.shape == (20000, 4) and X.shape == (20000, 16)
    assert np.all(np.isfinite(P)) and np.all(np.isfinite(X))
    assert peak_bytes < 500 * 1024 * 1024

    assert P[:, 0].min() >= MASS_RANGE[0] and P[:, 0].max() <= MASS_RANGE[1]
    assert P[:, 1].min() >= DRAG_RANGE[0] and P[:, 1].max() <= DRAG_RANGE[1]
    assert P[:, 2].min() >= STIFFNESS_RANGE[0] and P[:, 2].max() <= STIFFNESS_RANGE[1]
    assert P[:, 3].min() >= TEMP_RANGE[0] and P[:, 3].max() <= TEMP_RANGE[1]

    true_pos = _simulate_probe(P[:, 0], P[:, 1])
    pos_err = X[:, :PROBE_NUM_SAMPLES] - true_pos
    c2_err = X[:, 13] - (COMPRESSION_LOADS[0] / P[:, 2])
    c4_err = X[:, 14] - (COMPRESSION_LOADS[1] / P[:, 2])
    t_err = X[:, 15] - P[:, 3]

    assert abs(pos_err.mean()) < 5e-5
    assert 0.00088 < pos_err.std() < 0.00100
    assert abs(c2_err.mean()) < 1e-5 and 0.000095 < c2_err.std() < 0.000105
    assert abs(c4_err.mean()) < 1e-5 and 0.000095 < c4_err.std() < 0.000105
    assert abs(t_err.mean()) < 0.03 and 0.335 < t_err.std() < 0.365

    print(
        f"sensors.py self-tests passed: n=20000 in {elapsed:.3f}s, "
        f"peak={peak_bytes / (1024 * 1024):.1f}MB, "
        f"pos_std={pos_err.std() * CAM_PX_PER_M:.3f}px"
    )


if __name__ == "__main__":
    _run_self_tests()

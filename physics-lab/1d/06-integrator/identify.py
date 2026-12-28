"""TIWIZI Adaptive Physics Lab v1 - Parameter Identification (identify.py).

Trains a deterministic ensemble of 3 small NumPy MLPs with Adam to infer puck
mechanical parameters (mass, viscous drag rate b, compression stiffness k) from
16 raw calibration-probe observations, while reading temperature T directly from
the thermometer feature and clamping all outputs to valid physical bounds.

Dependencies: numpy only.

================================================================================
BROWSER PORT SPECIFICATION (for infer.js -> window.infer(model, obs))
================================================================================

1. RAW OBSERVATION LAYOUT (16 numbers per puck):
   obs[0..12] : 13 noisy puck center positions x0..x12 (meters) at times
                t = 0.00, 0.05, 0.10, ..., 0.60 s (initial true x = 0.10 m,
                rest; 1.6 N force pulse for first 0.10 s, then coasting).
   obs[13]    : c2, measured compression (meters) under 2 N load.
   obs[14]    : c4, measured compression (meters) under 4 N load.
   obs[15]    : T_obs, noisy contact thermometer reading (degC).

2. DERIVED FEATURE VECTOR f[0..30] (length 31, computed from obs[0..14]):
   Let clamp(v, lo, hi) = Math.min(hi, Math.max(lo, v)).
   Let x0..x12 = obs[0..12], c2 = obs[13], c4 = obs[14].

   Smoothed coasting anchors (centered at t = 0.15, 0.35, 0.55 s):
     p1 = (x2 + x3 + x4) / 3.0
     p2 = (x6 + x7 + x8) / 3.0
     p3 = (x10 + x11 + x12) / 3.0

   Displacements:
     d_total = x12 - x0
     d_p2    = p2 - 0.1
     d_p3    = p3 - 0.1
     d_early = p2 - p1
     d_late  = p3 - p2
     d_c1    = x7 - x2
     d_c2    = x12 - x7

   Inverse displacements (linearly related to mass):
     inv_d_total = 1.0 / Math.max(d_total, 0.02)
     inv_d_p3    = 1.0 / Math.max(d_p3, 0.02)
     inv_d_p2    = 1.0 / Math.max(d_p2, 0.015)
     inv_d_early = 1.0 / Math.max(d_early, 0.01)

   Slope ratios and log-decay rates (informative for viscous rate b):
     ratio_smooth = clamp(d_late / Math.max(d_early, 0.01), 0.1, 1.2)
     b_est_smooth = -5.0 * Math.log(clamp(ratio_smooth, 0.2, 1.1))
     ratio_half   = clamp(d_c2 / Math.max(d_c1, 0.01), 0.1, 1.2)
     b_est_half   = -4.0 * Math.log(clamp(ratio_half, 0.2, 1.1))
     ratio_p3_p2  = clamp(d_p3 / Math.max(d_p2, 0.015), 1.0, 2.5)

   Inverse compressions (linearly related to compression stiffness k):
     inv_c2 = 2.0 / Math.max(c2, 0.0004)
     inv_c4 = 4.0 / Math.max(c4, 0.0008)
     k_ls   = 20.0 / Math.max(2.0 * c2 + 4.0 * c4, 0.004)

   Exact 31-element feature ordering:
     f[0..12] = x0..x12
     f[13]    = c2
     f[14]    = c4
     f[15]    = d_total
     f[16]    = d_p3
     f[17]    = d_early
     f[18]    = d_late
     f[19]    = inv_d_total
     f[20]    = inv_d_p3
     f[21]    = inv_d_p2
     f[22]    = inv_d_early
     f[23]    = ratio_smooth
     f[24]    = b_est_smooth
     f[25]    = ratio_half
     f[26]    = b_est_half
     f[27]    = ratio_p3_p2
     f[28]    = inv_c2
     f[29]    = inv_c4
     f[30]    = k_ls

3. MODEL JSON SCHEMA (returned by train(X, P, seed)):
   {
     "version": 1,               // integer schema version
     "feature_dim": 31,          // length of derived feature vector f
     "activation": "tanh",       // hidden-layer activation; final layer is linear
     "temp_index": 15,           // raw obs index for direct temperature readout
     "x_mean": [31 floats],      // input feature means for z-score standardization
     "x_std":  [31 floats],      // input feature stds for z-score standardization
     "y_mean": [3 floats],       // target means for [mass, b, k]
     "y_std":  [3 floats],       // target stds for [mass, b, k]
     "bounds": [                 // [min, max] clamping ranges for [mass, b, k, T]
       [0.16, 0.65],
       [0.45, 1.5],
       [300.0, 2200.0],
       [18.0, 52.0]
     ],
     "mlps": [                   // list of 3 MLP objects (ensemble)
       {
         "layers": [             // dense layers in forward order: 31->36->24->3
           {"W": [[31][36]], "b": [36]},
           {"W": [[36][24]], "b": [24]},
           {"W": [[24][3]],  "b": [3]}
         ]
       },
       ...
     ]
   }

4. INFERENCE ALGORITHM (single puck obs[0..15] -> [mass, b, k, T]):
   a) Compute 31-element feature vector f from obs[0..14].
   b) Standardize: h[i] = (f[i] - model.x_mean[i]) / model.x_std[i], i = 0..30.
   c) Initialize acc = [0, 0, 0].
   d) For each mlp in model.mlps:
        a = h
        For layer index l = 0 .. mlp.layers.length - 1:
          W = mlp.layers[l].W  (shape in_dim x out_dim, row-major)
          b = mlp.layers[l].b  (length out_dim)
          For j = 0 .. out_dim - 1:
            z = b[j] + sum_{i=0..in_dim-1}(a[i] * W[i][j])
            next_a[j] = (l < mlp.layers.length - 1) ? Math.tanh(z) : z
          a = next_a
        For j = 0..2: acc[j] += a[j]
   e) Ensemble average, unstandardize, and clamp mechanical parameters:
        M = model.mlps.length
        For j = 0..2:
          raw_y = (acc[j] / M) * model.y_std[j] + model.y_mean[j]
          out[j] = clamp(raw_y, model.bounds[j][0], model.bounds[j][1])
   f) Direct temperature readout with clamping:
        out[3] = clamp(obs[model.temp_index], model.bounds[3][0], model.bounds[3][1])
   g) For browser window.infer(model, obsPair) where obsPair = [obsA, obsB]:
        return [inferSingle(model, obsPair[0]), inferSingle(model, obsPair[1])].
"""

import numpy as np


PARAM_BOUNDS = (
    (0.16, 0.65),
    (0.45, 1.5),
    (300.0, 2200.0),
    (18.0, 52.0),
)
TEMP_INDEX = 15
FEATURE_DIM = 31
ENSEMBLE_SIZE = 3
HIDDEN_SIZES = (36, 24)
DEFAULT_EPOCHS = 55
DEFAULT_BATCH_SIZE = 256
LR_MAX = 5e-3
LR_MIN = 1e-4
WEIGHT_DECAY = 1e-4


def _extract_features(X):
    """Build the 31-column mechanical feature matrix from raw observations [n, 16]."""
    x0 = X[:, 0]
    x2 = X[:, 2]
    x3 = X[:, 3]
    x4 = X[:, 4]
    x6 = X[:, 6]
    x7 = X[:, 7]
    x8 = X[:, 8]
    x10 = X[:, 10]
    x11 = X[:, 11]
    x12 = X[:, 12]
    c2 = X[:, 13]
    c4 = X[:, 14]

    p1 = (x2 + x3 + x4) / 3.0
    p2 = (x6 + x7 + x8) / 3.0
    p3 = (x10 + x11 + x12) / 3.0

    d_total = x12 - x0
    d_p2 = p2 - 0.1
    d_p3 = p3 - 0.1
    d_early = p2 - p1
    d_late = p3 - p2
    d_c1 = x7 - x2
    d_c2 = x12 - x7

    inv_d_total = 1.0 / np.maximum(d_total, 0.02)
    inv_d_p3 = 1.0 / np.maximum(d_p3, 0.02)
    inv_d_p2 = 1.0 / np.maximum(d_p2, 0.015)
    inv_d_early = 1.0 / np.maximum(d_early, 0.01)

    ratio_smooth = np.clip(d_late / np.maximum(d_early, 0.01), 0.1, 1.2)
    b_est_smooth = -5.0 * np.log(np.clip(ratio_smooth, 0.2, 1.1))
    ratio_half = np.clip(d_c2 / np.maximum(d_c1, 0.01), 0.1, 1.2)
    b_est_half = -4.0 * np.log(np.clip(ratio_half, 0.2, 1.1))
    ratio_p3_p2 = np.clip(d_p3 / np.maximum(d_p2, 0.015), 1.0, 2.5)

    inv_c2 = 2.0 / np.maximum(c2, 0.0004)
    inv_c4 = 4.0 / np.maximum(c4, 0.0008)
    k_ls = 20.0 / np.maximum(2.0 * c2 + 4.0 * c4, 0.004)

    derived = np.column_stack(
        (
            d_total,
            d_p3,
            d_early,
            d_late,
            inv_d_total,
            inv_d_p3,
            inv_d_p2,
            inv_d_early,
            ratio_smooth,
            b_est_smooth,
            ratio_half,
            b_est_half,
            ratio_p3_p2,
            inv_c2,
            inv_c4,
            k_ls,
        )
    )
    return np.concatenate((X[:, :15], derived), axis=1)


def _init_mlp(dims, rng):
    """Initialize MLP weights (Xavier normal) and zero biases."""
    Ws = []
    bs = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        scale = np.sqrt(2.0 / float(d_in + d_out))
        Ws.append(rng.normal(0.0, scale, size=(d_in, d_out)))
        bs.append(np.zeros(d_out, dtype=np.float64))
    return Ws, bs


def _forward_mlp(X_in, Ws, bs):
    """Forward pass through tanh hidden layers and linear output layer."""
    a = X_in
    last = len(Ws) - 1
    for li in range(len(Ws)):
        z = a @ Ws[li] + bs[li]
        a = np.tanh(z) if li < last else z
    return a


def _train_single_mlp(X_tr, Y_tr, X_va, Y_va, y_std, member_idx, seed):
    """Train one MLP with NumPy backprop and Adam, returning best validation weights."""
    rng = np.random.default_rng(int(seed))
    dims = (X_tr.shape[1], HIDDEN_SIZES[0], HIDDEN_SIZES[1], 3)
    Ws, bs = _init_mlp(dims, rng)

    mW = [np.zeros_like(w) for w in Ws]
    vW = [np.zeros_like(w) for w in Ws]
    mb = [np.zeros_like(b) for b in bs]
    vb = [np.zeros_like(b) for b in bs]

    n_tr = X_tr.shape[0]
    batch_size = min(DEFAULT_BATCH_SIZE, n_tr)
    epochs = DEFAULT_EPOCHS
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    step = 0

    best_val_mse = float("inf")
    best_Ws = [w.copy() for w in Ws]
    best_bs = [b.copy() for b in bs]

    for epoch in range(epochs):
        progress = epoch / float(max(epochs - 1, 1))
        lr = LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + np.cos(np.pi * progress))
        perm = rng.permutation(n_tr)
        epoch_sq_err = 0.0

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = Y_tr[idx]
            bsz = xb.shape[0]

            a1 = np.tanh(xb @ Ws[0] + bs[0])
            a2 = np.tanh(a1 @ Ws[1] + bs[1])
            pred = a2 @ Ws[2] + bs[2]

            diff = pred - yb
            epoch_sq_err += float(np.sum(diff * diff))

            d_out = (2.0 / (bsz * 3.0)) * diff
            gW2 = a2.T @ d_out + WEIGHT_DECAY * Ws[2]
            gb2 = d_out.sum(axis=0)

            dz2 = (d_out @ Ws[2].T) * (1.0 - a2 * a2)
            gW1 = a1.T @ dz2 + WEIGHT_DECAY * Ws[1]
            gb1 = dz2.sum(axis=0)

            dz1 = (dz2 @ Ws[1].T) * (1.0 - a1 * a1)
            gW0 = xb.T @ dz1 + WEIGHT_DECAY * Ws[0]
            gb0 = dz1.sum(axis=0)

            step += 1
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            sqrt_bc2 = np.sqrt(bc2)
            step_size = lr * sqrt_bc2 / bc1
            eps_hat = eps * sqrt_bc2

            gWs = (gW0, gW1, gW2)
            gbs = (gb0, gb1, gb2)
            for li in range(3):
                mW[li] *= beta1
                mW[li] += (1.0 - beta1) * gWs[li]
                vW[li] *= beta2
                vW[li] += (1.0 - beta2) * (gWs[li] * gWs[li])
                Ws[li] -= step_size * mW[li] / (np.sqrt(vW[li]) + eps_hat)

                mb[li] *= beta1
                mb[li] += (1.0 - beta1) * gbs[li]
                vb[li] *= beta2
                vb[li] += (1.0 - beta2) * (gbs[li] * gbs[li])
                bs[li] -= step_size * mb[li] / (np.sqrt(vb[li]) + eps_hat)

        train_mse = epoch_sq_err / float(n_tr * 3)
        val_pred = _forward_mlp(X_va, Ws, bs)
        val_err = val_pred - Y_va
        val_mse = float(np.mean(val_err * val_err))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_Ws = [w.copy() for w in Ws]
            best_bs = [b.copy() for b in bs]

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            rmse = np.sqrt(np.mean(val_err * val_err, axis=0)) * y_std
            print(
                f"[identify] mlp {member_idx + 1}/{ENSEMBLE_SIZE} "
                f"epoch {epoch + 1:2d}/{epochs} lr={lr:.5f} "
                f"train_mse={train_mse:.5f} val_mse={val_mse:.5f} "
                f"val_rmse=(m={rmse[0]:.4f}, b={rmse[1]:.4f}, k={rmse[2]:.2f})",
                flush=True,
            )

    return best_Ws, best_bs, best_val_mse


def train(X, P, seed=0):
    """Train a 3-MLP ensemble on observations X [n, 16] and targets P [n, 4].

    Returns a JSON-serializable dict model compatible with predict() and infer.js.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    P_arr = np.asarray(P, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != 16:
        raise ValueError(f"Expected X with shape (n, 16), got {X_arr.shape}")
    if P_arr.ndim != 2 or P_arr.shape[1] != 4:
        raise ValueError(f"Expected P with shape (n, 4), got {P_arr.shape}")
    if X_arr.shape[0] != P_arr.shape[0] or X_arr.shape[0] == 0:
        raise ValueError(
            f"Mismatched or empty dataset: X={X_arr.shape}, P={P_arr.shape}"
        )

    n = X_arr.shape[0]
    F = _extract_features(X_arr)
    Y = P_arr[:, :3]

    x_mean = F.mean(axis=0)
    x_std = F.std(axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)
    Fn = (F - x_mean) / x_std

    y_mean = Y.mean(axis=0)
    y_std = Y.std(axis=0)
    y_std = np.where(y_std < 1e-8, 1.0, y_std)
    Yn = (Y - y_mean) / y_std

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    member_seeds = rng.integers(0, 2**31 - 1, size=ENSEMBLE_SIZE)

    print(
        f"[identify] training {ENSEMBLE_SIZE} MLPs {FEATURE_DIM}->"
        f"{HIDDEN_SIZES[0]}->{HIDDEN_SIZES[1]}->3 on n={n} examples "
        f"({DEFAULT_EPOCHS} epochs, batch={min(DEFAULT_BATCH_SIZE, n)}, seed={int(seed)})",
        flush=True,
    )

    mlps_json = []
    for m_idx in range(ENSEMBLE_SIZE):
        if n >= 20:
            val_size = max(1, n // 10)
            va_start = m_idx * val_size
            va_end = va_start + val_size
            va_idx = perm[va_start:va_end]
            tr_idx = np.concatenate((perm[:va_start], perm[va_end:]))
        else:
            tr_idx = perm
            va_idx = perm

        best_Ws, best_bs, best_val_mse = _train_single_mlp(
            Fn[tr_idx],
            Yn[tr_idx],
            Fn[va_idx],
            Yn[va_idx],
            y_std,
            m_idx,
            int(member_seeds[m_idx]),
        )
        print(
            f"[identify] mlp {m_idx + 1}/{ENSEMBLE_SIZE} best_val_mse={best_val_mse:.5f}",
            flush=True,
        )

        layers = [
            {"W": w.tolist(), "b": b.tolist()}
            for w, b in zip(best_Ws, best_bs)
        ]
        mlps_json.append({"layers": layers})

    model = {
        "version": 1,
        "feature_dim": FEATURE_DIM,
        "activation": "tanh",
        "temp_index": TEMP_INDEX,
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
        "bounds": [[float(lo), float(hi)] for lo, hi in PARAM_BOUNDS],
        "mlps": mlps_json,
    }

    preds = predict(model, X_arr)
    ens_rmse = np.sqrt(np.mean((preds - P_arr) ** 2, axis=0))
    print(
        f"[identify] ensemble done rmse=(m={ens_rmse[0]:.4f}, b={ens_rmse[1]:.4f}, "
        f"k={ens_rmse[2]:.2f}, T={ens_rmse[3]:.4f})",
        flush=True,
    )
    return model


def predict(model, X):
    """Predict puck parameters [n, 4] = [mass, b, k, T] from raw observations [n, 16]."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != 16:
        raise ValueError(f"Expected X with shape (n, 16), got {X_arr.shape}")
    n = X_arr.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float64)

    F = _extract_features(X_arr)
    x_mean = np.asarray(model["x_mean"], dtype=np.float64)
    x_std = np.asarray(model["x_std"], dtype=np.float64)
    y_mean = np.asarray(model["y_mean"], dtype=np.float64)
    y_std = np.asarray(model["y_std"], dtype=np.float64)
    bounds = model["bounds"]
    temp_index = int(model["temp_index"])

    Fn = (F - x_mean) / x_std

    mlps = model["mlps"]
    acc = np.zeros((n, 3), dtype=np.float64)
    for mlp in mlps:
        layers = mlp["layers"]
        a = Fn
        last = len(layers) - 1
        for li, layer in enumerate(layers):
            W = np.asarray(layer["W"], dtype=np.float64)
            b = np.asarray(layer["b"], dtype=np.float64)
            z = a @ W + b
            a = np.tanh(z) if li < last else z
        acc += a

    pred_mbk = (acc / float(len(mlps))) * y_std + y_mean

    out = np.empty((n, 4), dtype=np.float64)
    for j in range(3):
        lo = float(bounds[j][0])
        hi = float(bounds[j][1])
        out[:, j] = np.clip(pred_mbk[:, j], lo, hi)
    t_lo = float(bounds[3][0])
    t_hi = float(bounds[3][1])
    out[:, 3] = np.clip(X_arr[:, temp_index], t_lo, t_hi)
    return out

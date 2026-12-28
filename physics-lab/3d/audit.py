import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

EXPECTED_FAMILIES = ("impact", "glance", "loft", "tip", "ramp", "gate")
EXPECTED_SHAPES = {"box", "cylinder", "sphere"}
GOAL_MM = 180.0
MOTION_EPS_M = 0.005
DELTA_THRESH_M = 0.025
ROT_THRESH_DEG = 5.0
QUAT_TOL = 1e-3


def r(val, nd=4):
    return round(float(val), nd)


def load_data_js(path="data.js"):
    raw = Path(path).read_text(encoding="utf-8-sig")
    if "=" not in raw:
        raise ValueError("data.js missing '=' assignment")
    body = raw.split("=", 1)[1].strip()
    if body.endswith(";"):
        body = body[:-1].strip()
    return json.loads(body)


def max_rot_deg(quats):
    norms = np.linalg.norm(quats, axis=1, keepdims=True)
    q = quats / np.where(norms > 0.0, norms, 1.0)
    dots = np.clip(np.abs(q @ q[0]), 0.0, 1.0)
    return float(np.rad2deg(2.0 * np.arccos(dots)).max())


def cluster_bootstrap(sums, cnts, n_boot=10000, seed=42):
    n = len(sums)
    if n == 0 or cnts.sum() == 0:
        return {"mean_mm": None, "ci95_mm": [None, None], "se_mm": None, "p_le_0": None, "n_clusters": 0, "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "mean_mm": r(sums.sum() / cnts.sum()),
        "ci95_mm": [r(lo), r(hi)],
        "se_mm": r(vals.std(ddof=1)),
        "p_le_0": r(np.mean(vals <= 0.0), 5),
        "n_clusters": int(n),
        "n_boot": int(n_boot),
    }


def main():
    data = load_data_js("data.js")
    metrics = data.get("metrics", {})
    scenes = data.get("scenes", [])

    issues = []
    family_scene_counts = Counter()
    shapes_seen = set()
    pose_values_total = 0
    pose_values_finite = 0
    tracks_total = 0
    tracks_valid_shape = 0
    quats_checked = 0
    quats_bad = 0
    max_quat_err = 0.0
    obs_bad = 0
    param_oob = 0

    mass_errs_g = []
    fric_errs = []

    trials = []
    fam_trials = defaultdict(list)
    scene_gain_sums = []
    scene_trial_cnts = []

    goal_pred_errs = []
    goal_prior_errs = []
    goal_oracle_errs = []
    goal_active_pred = []
    goal_active_prior = []
    goal_pred_matches_oracle = 0
    goal_prior_matches_oracle = 0

    stationary_b_trials = 0
    stationary_b_scenes = 0
    no_motion_a_trials = 0
    no_motion_a_ids = []
    min_a_disp_m = float("inf")

    traj_z_gt = {"any": 0, "A": 0, "B": 0}
    traj_y_gt = {"any": 0, "A": 0, "B": 0}
    traj_rot = {"any": 0, "A": 0, "B": 0}
    traj_all3_any = 0

    for sc in scenes:
        sid = sc.get("id")
        fam = sc.get("family")
        family_scene_counts[fam] += 1

        objs = sc.get("objects", [])
        if len(objs) != 2 or [o.get("name") for o in objs] != ["A", "B"]:
            issues.append(f"scene {sid}: expected objects A and B")
        for o in objs:
            shapes_seen.add(o.get("shape"))
            obs = np.asarray(o.get("obs", []), dtype=float)
            if obs.shape != (13,) or not np.all(np.isfinite(obs)):
                obs_bad += 1
            sz = np.asarray(o.get("size", []), dtype=float)
            if sz.shape != (3,) or not np.all(np.isfinite(sz)) or np.any(sz <= 0):
                issues.append(f"scene {sid} obj {o.get('name')}: bad size")
            tr = o.get("truth", [])
            es = o.get("est", [])
            if len(tr) == 2 and len(es) == 2 and np.all(np.isfinite(tr)) and np.all(np.isfinite(es)):
                if not (0.10 - 1e-6 <= tr[0] <= 0.48 + 1e-6 and 0.12 - 1e-6 <= tr[1] <= 0.58 + 1e-6):
                    param_oob += 1
                mass_errs_g.append(abs(float(es[0]) - float(tr[0])) * 1000.0)
                fric_errs.append(abs(float(es[1]) - float(tr[1])))
            else:
                issues.append(f"scene {sid} obj {o.get('name')}: invalid truth/est")

        for st in sc.get("static", []):
            pose = np.asarray(st.get("pose", []), dtype=float)
            pose_values_total += pose.size
            pose_values_finite += int(np.isfinite(pose).sum())
            if pose.shape != (7,) or not np.all(np.isfinite(pose)):
                issues.append(f"scene {sid}: invalid static pose")
            else:
                qerr = abs(float(np.linalg.norm(pose[3:7])) - 1.0)
                quats_checked += 1
                max_quat_err = max(max_quat_err, qerr)
                if qerr > QUAT_TOL:
                    quats_bad += 1

        actions = sc.get("actions", [])
        if len(actions) != 5:
            issues.append(f"scene {sid}: expected 5 actions, got {len(actions)}")

        sc_gains = []
        d_real_list, d_pred_list, d_prior_list = [], [], []
        sc_b_moved = False

        for a_idx, act in enumerate(actions):
            arrs = {}
            ok = True
            for key in ("real", "pred", "prior"):
                tracks_total += 1
                arr = np.asarray(act.get(key, []), dtype=float)
                pose_values_total += arr.size
                fin = np.isfinite(arr)
                pose_values_finite += int(fin.sum())
                if arr.shape != (61, 14) or not np.all(fin):
                    issues.append(f"scene {sid} act {a_idx} {key}: bad shape/nonfinite {arr.shape}")
                    ok = False
                    continue
                tracks_valid_shape += 1
                for sl in (slice(3, 7), slice(10, 14)):
                    qerrs = np.abs(np.linalg.norm(arr[:, sl], axis=1) - 1.0)
                    quats_checked += len(qerrs)
                    bad = int(np.sum(qerrs > QUAT_TOL))
                    quats_bad += bad
                    max_quat_err = max(max_quat_err, float(qerrs.max()))
                arrs[key] = arr

            if not ok:
                continue

            real, pred, prior = arrs["real"], arrs["pred"], arrs["prior"]

            def final_err_mm(tr_arr):
                e_a = np.linalg.norm(tr_arr[-1, 0:3] - real[-1, 0:3]) * 1000.0
                e_b = np.linalg.norm(tr_arr[-1, 7:10] - real[-1, 7:10]) * 1000.0
                return 0.5 * (e_a + e_b)

            pe = float(final_err_mm(pred))
            re = float(final_err_mm(prior))
            gain = re - pe

            rec = {
                "scene_id": sid,
                "family": fam,
                "action_idx": a_idx,
                "force": float(act.get("force", np.nan)),
                "pred_err_mm": pe,
                "prior_err_mm": re,
                "gain_mm": gain,
            }
            trials.append(rec)
            fam_trials[fam].append(rec)
            sc_gains.append(gain)

            d_real_list.append(float(np.linalg.norm(real[-1, 7:10] - real[0, 7:10]) * 1000.0))
            d_pred_list.append(float(np.linalg.norm(pred[-1, 7:10] - pred[0, 7:10]) * 1000.0))
            d_prior_list.append(float(np.linalg.norm(prior[-1, 7:10] - prior[0, 7:10]) * 1000.0))

            disp_a = float(np.linalg.norm(real[:, 0:3] - real[0, 0:3], axis=1).max())
            disp_b = float(np.linalg.norm(real[:, 7:10] - real[0, 7:10], axis=1).max())
            min_a_disp_m = min(min_a_disp_m, disp_a)
            if disp_a < MOTION_EPS_M:
                no_motion_a_trials += 1
                no_motion_a_ids.append({"scene_id": sid, "family": fam, "action_idx": a_idx, "force": rec["force"], "max_disp_m": r(disp_a, 5)})
            if disp_b < MOTION_EPS_M:
                stationary_b_trials += 1
            else:
                sc_b_moved = True

            za = float(np.ptp(real[:, 2])) > DELTA_THRESH_M
            zb = float(np.ptp(real[:, 9])) > DELTA_THRESH_M
            ya = float(np.ptp(real[:, 1])) > DELTA_THRESH_M
            yb = float(np.ptp(real[:, 8])) > DELTA_THRESH_M
            ra = max_rot_deg(real[:, 3:7]) > ROT_THRESH_DEG
            rb = max_rot_deg(real[:, 10:14]) > ROT_THRESH_DEG

            traj_z_gt["A"] += int(za)
            traj_z_gt["B"] += int(zb)
            traj_z_gt["any"] += int(za or zb)
            traj_y_gt["A"] += int(ya)
            traj_y_gt["B"] += int(yb)
            traj_y_gt["any"] += int(ya or yb)
            traj_rot["A"] += int(ra)
            traj_rot["B"] += int(rb)
            traj_rot["any"] += int(ra or rb)
            traj_all3_any += int((za or zb) and (ya or yb) and (ra or rb))

        if sc_gains:
            scene_gain_sums.append(sum(sc_gains))
            scene_trial_cnts.append(len(sc_gains))
        if not sc_b_moved:
            stationary_b_scenes += 1

        if d_real_list:
            dr = np.asarray(d_real_list)
            dp = np.asarray(d_pred_list)
            dq = np.asarray(d_prior_list)
            ip = int(np.argmin(np.abs(dp - GOAL_MM)))
            iq = int(np.argmin(np.abs(dq - GOAL_MM)))
            io = int(np.argmin(np.abs(dr - GOAL_MM)))
            ep = float(abs(dr[ip] - GOAL_MM))
            eq = float(abs(dr[iq] - GOAL_MM))
            eo = float(abs(dr[io] - GOAL_MM))
            goal_pred_errs.append(ep)
            goal_prior_errs.append(eq)
            goal_oracle_errs.append(eo)
            goal_pred_matches_oracle += int(ip == io)
            goal_prior_matches_oracle += int(iq == io)
            if sc_b_moved:
                goal_active_pred.append(ep)
                goal_active_prior.append(eq)

    pred_arr = np.asarray([t["pred_err_mm"] for t in trials], dtype=float)
    prior_arr = np.asarray([t["prior_err_mm"] for t in trials], dtype=float)
    gain_arr = prior_arr - pred_arr

    repro_mae = float(pred_arr.mean()) if len(pred_arr) else np.nan
    repro_prior = float(prior_arr.mean()) if len(prior_arr) else np.nan
    repro_mass_g = float(np.mean(mass_errs_g)) if mass_errs_g else np.nan
    repro_fric = float(np.mean(fric_errs)) if fric_errs else np.nan

    rep_fam = metrics.get("families", {})
    family_breakdown = {}
    fam_mismatch = []
    for fam in EXPECTED_FAMILIES:
        fl = fam_trials.get(fam, [])
        fp = np.asarray([t["pred_err_mm"] for t in fl], dtype=float)
        fr = np.asarray([t["prior_err_mm"] for t in fl], dtype=float)
        fg = fr - fp
        rf = rep_fam.get(fam, {})
        mae_f = float(fp.mean()) if len(fp) else np.nan
        pri_f = float(fr.mean()) if len(fr) else np.nan
        d_mae = abs(mae_f - float(rf["maeMm"])) if "maeMm" in rf and len(fp) else None
        d_pri = abs(pri_f - float(rf["priorMm"])) if "priorMm" in rf and len(fr) else None
        if (d_mae is not None and d_mae > 0.1) or (d_pri is not None and d_pri > 0.1) or rf.get("n") != len(fl):
            fam_mismatch.append(fam)
        family_breakdown[fam] = {
            "scenes": int(family_scene_counts.get(fam, 0)),
            "n": len(fl),
            "mae_mm": r(mae_f) if len(fp) else None,
            "prior_mae_mm": r(pri_f) if len(fr) else None,
            "median_mm": r(np.median(fp)) if len(fp) else None,
            "prior_median_mm": r(np.median(fr)) if len(fr) else None,
            "mean_gain_mm": r(fg.mean()) if len(fg) else None,
            "frac_improved": r(np.mean(fg > 0.0)) if len(fg) else None,
            "reported_mae_diff_mm": r(d_mae) if d_mae is not None else None,
            "reported_prior_diff_mm": r(d_pri) if d_pri is not None else None,
        }

    worst5 = [
        {
            "scene_id": t["scene_id"],
            "family": t["family"],
            "action_idx": t["action_idx"],
            "force_N": r(t["force"], 3),
            "pred_err_mm": r(t["pred_err_mm"], 3),
            "prior_err_mm": r(t["prior_err_mm"], 3),
            "gain_mm": r(t["gain_mm"], 3),
        }
        for t in sorted(trials, key=lambda x: x["pred_err_mm"], reverse=True)[:5]
    ]

    gp = np.asarray(goal_pred_errs, dtype=float)
    gq = np.asarray(goal_prior_errs, dtype=float)
    go = np.asarray(goal_oracle_errs, dtype=float)
    gg = gq - gp

    gap = np.asarray(goal_active_pred, dtype=float)
    gaq = np.asarray(goal_active_prior, dtype=float)

    diffs_metrics = {
        "n_match": len(trials) == metrics.get("n"),
        "mae_mm_abs_diff": r(abs(repro_mae - float(metrics["maeMm"]))) if "maeMm" in metrics else None,
        "prior_mm_abs_diff": r(abs(repro_prior - float(metrics["priorMm"]))) if "priorMm" in metrics else None,
        "mass_g_abs_diff": r(abs(repro_mass_g - float(metrics["massG"]))) if "massG" in metrics else None,
        "friction_abs_diff": r(abs(repro_fric - float(metrics["friction"])), 5) if "friction" in metrics else None,
        "family_mismatches": fam_mismatch,
    }

    checks_pass = (
        len(scenes) == 72
        and all(family_scene_counts.get(f, 0) == 12 for f in EXPECTED_FAMILIES)
        and len(trials) == 360
        and EXPECTED_SHAPES.issubset(shapes_seen)
        and pose_values_total == pose_values_finite
        and tracks_total == tracks_valid_shape
        and quats_bad == 0
        and obs_bad == 0
        and param_oob == 0
        and not issues
        and diffs_metrics["n_match"]
        and (diffs_metrics["mae_mm_abs_diff"] is not None and diffs_metrics["mae_mm_abs_diff"] <= 0.1)
        and (diffs_metrics["prior_mm_abs_diff"] is not None and diffs_metrics["prior_mm_abs_diff"] <= 0.1)
        and not fam_mismatch
    )

    report = {
        "pass": bool(checks_pass),
        "integrity": {
            "scenes_total": len(scenes),
            "trials_total": len(trials),
            "family_scene_counts": {f: int(family_scene_counts.get(f, 0)) for f in EXPECTED_FAMILIES},
            "unexpected_families": sorted(set(family_scene_counts) - set(EXPECTED_FAMILIES)),
            "shapes_seen": sorted(s for s in shapes_seen if s is not None),
            "has_required_shapes": EXPECTED_SHAPES.issubset(shapes_seen),
            "tracks_checked": tracks_total,
            "tracks_valid_61x14": tracks_valid_shape,
            "pose_values_total": pose_values_total,
            "pose_values_finite": pose_values_finite,
            "quats_checked": quats_checked,
            "quats_bad_tol_1e-3": quats_bad,
            "max_quat_norm_err": r(max_quat_err, 6),
            "bad_obs_count": obs_bad,
            "truth_param_oob_count": param_oob,
            "issues_count": len(issues),
            "issues_sample": issues[:20],
        },
        "reproduced_metrics": {
            "n": len(trials),
            "mae_mm": r(repro_mae),
            "prior_mae_mm": r(repro_prior),
            "median_mm": r(np.median(pred_arr)) if len(pred_arr) else None,
            "prior_median_mm": r(np.median(prior_arr)) if len(prior_arr) else None,
            "mean_gain_mm": r(gain_arr.mean()) if len(gain_arr) else None,
            "median_gain_mm": r(np.median(gain_arr)) if len(gain_arr) else None,
            "frac_improved": r(np.mean(gain_arr > 0.0)) if len(gain_arr) else None,
            "improved_count": int(np.sum(gain_arr > 0.0)),
            "mass_mae_g": r(repro_mass_g),
            "friction_mae": r(repro_fric, 5),
            "reported_metrics": {k: metrics.get(k) for k in ("n", "maeMm", "priorMm", "massG", "friction", "trainN")},
            "vs_reported": diffs_metrics,
        },
        "cluster_bootstrap_gain": cluster_bootstrap(
            np.asarray(scene_gain_sums, dtype=float),
            np.asarray(scene_trial_cnts, dtype=float),
        ),
        "worst_5_trials": worst5,
        "family_breakdown": family_breakdown,
        "goal_task_180mm_B": {
            "target_mm": GOAL_MM,
            "scenes": len(gp),
            "pred_mae_mm": r(gp.mean()) if len(gp) else None,
            "prior_mae_mm": r(gq.mean()) if len(gq) else None,
            "oracle_mae_mm": r(go.mean()) if len(go) else None,
            "pred_median_mm": r(np.median(gp)) if len(gp) else None,
            "prior_median_mm": r(np.median(gq)) if len(gq) else None,
            "mean_gain_mm": r(gg.mean()) if len(gg) else None,
            "frac_improved": r(np.mean(gg > 0.0)) if len(gg) else None,
            "frac_tied": r(np.mean(np.isclose(gg, 0.0))) if len(gg) else None,
            "pred_oracle_match_count": goal_pred_matches_oracle,
            "prior_oracle_match_count": goal_prior_matches_oracle,
            "scene_bootstrap_gain": cluster_bootstrap(gg, np.ones(len(gg), dtype=float)),
            "active_B_subset": {
                "scenes": len(gap),
                "pred_mae_mm": r(gap.mean()) if len(gap) else None,
                "prior_mae_mm": r(gaq.mean()) if len(gaq) else None,
                "mean_gain_mm": r((gaq - gap).mean()) if len(gap) else None,
                "frac_improved": r(np.mean(gaq > gap)) if len(gap) else None,
            },
        },
        "motion_diagnostics_real": {
            "thresholds": {"stationary_m": MOTION_EPS_M, "delta_yz_m": DELTA_THRESH_M, "rotation_deg": ROT_THRESH_DEG},
            "stationary_B_trials": stationary_b_trials,
            "stationary_B_scenes": stationary_b_scenes,
            "degenerate_no_motion_A_trials": no_motion_a_trials,
            "min_A_max_disp_m": r(min_a_disp_m, 5) if np.isfinite(min_a_disp_m) else None,
            "degenerate_no_motion_A_sample": no_motion_a_ids[:10],
            "trajectories_z_change_gt_25mm": traj_z_gt,
            "trajectories_y_change_gt_25mm": traj_y_gt,
            "trajectories_rotated_gt_5deg": traj_rot,
            "trajectories_all_three_any_body": traj_all3_any,
        },
    }

    out = json.dumps(report, indent=2)
    Path("qa.json").write_text(out + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

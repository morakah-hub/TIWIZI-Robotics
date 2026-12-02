r"""Goal-conditioned recovery in a persistent pick-and-place episode (v0.8 milestone 1).

    .\.venv\Scripts\python.exe recovery.py --demo                                  # headless demonstration
    .\.venv\Scripts\python.exe recovery.py --case L1:harmful --method goal_aware   # one case, one method
    .\.venv\Scripts\python.exe recovery.py --batch --jobs 2                        # all cases x methods

Every case runs for the same observation window (configs/recovery.yaml `recovery.horizon`) with matched
layouts, coworker scripts and planner seeds across methods. Results: JSON (every episode, with jobs,
decisions and the coworker log) and CSV (one row per episode) under results/v0.8/recovery/.
"""

import argparse
import copy
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from simulation.persistent import (POLICIES, Coworker, OrderBook, PersistentEpisode, PersistentSettings,
                                   WorkOrder, _recipe_episode_class)
from simulation.runner import load_config

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "recovery.yaml"
OUT = ROOT / "results" / "v0.8" / "recovery"
OUT_RAIL = ROOT / "results" / "v0.8" / "recovery_rail"


def resolve_actions(actions: list[dict], layout: dict) -> list[dict]:
    out = []
    for a in copy.deepcopy(actions):
        if isinstance(a.get("to"), str):
            a["to"] = list(layout[a["to"]])
        if "issue_order" in a and isinstance(a["issue_order"].get("target"), str):
            a["issue_order"]["target"] = list(layout[a["issue_order"]["target"]])
        out.append(a)
    return out


def case_list(cfg: dict) -> list[dict]:
    rec = cfg["recovery"]
    cases = []
    for lay in cfg["layouts"]:
        for name in cfg.get("batch_interventions") or cfg["interventions"]:
            cases.append({"id": f"{lay['name']}:{name}", "layout": lay["name"], "intervention": name, "fault": None})
    for fc in cfg.get("extra_cases") or []:
        suffix = "+place_offset_fault" if fc.get("fault") else ""
        cases.append({"id": f"{fc['layout']}:{fc['intervention']}{suffix}", "layout": fc["layout"],
                      "intervention": fc["intervention"], "fault": fc.get("fault")})
    return cases


def build(cfg: dict, spec: dict, method: str, **episode_kwargs) -> PersistentEpisode:
    rec = cfg["recovery"]
    lay = next(l for l in cfg["layouts"] if l["name"] == spec["layout"])
    succ = cfg["pick_place"]["success"]
    tol, tilt = float(succ["place_tolerance"]), float(succ["tilt_tolerance_deg"])
    case = {"name": spec["id"], "object": lay["object"], "place": lay["A"], "seed": lay.get("seed", 0),
            "mass": lay.get("mass", cfg["pick_place"]["object"]["mass"])}
    if spec.get("fault"):
        case["fault"] = spec["fault"]
    orders = OrderBook([WorkOrder("A", tuple(lay["A"]), tol, tilt, float(rec["order_time"]))])
    actions = resolve_actions(cfg["interventions"][spec["intervention"]], lay)
    coworker = Coworker(actions, orders, tol, tilt) if actions else None
    settings = PersistentSettings.from_config(rec)
    z = cfg["pick_place"]["table_height"] + cfg["pick_place"]["object"]["half_size"][2]
    base, _, extra = method.partition("+")
    policy = POLICIES[base](z, {"change_threshold": rec.get("change_threshold", 0.002)})
    if "fixture" not in cfg:  # the open-table scene of milestone 1
        return PersistentEpisode(copy.deepcopy(cfg), case, policy, orders, coworker, settings, **episode_kwargs)
    # Scene with a fixture (configs/recovery_rail.yaml): rail pose override; the recipe only for "+recipe".
    from simulation.skills import load_recipe, with_fixture, yaw_quat
    fx = cfg["fixture"]
    c = with_fixture(cfg, {"bodies": {"fixture": {"pos": [*fx["rail_center"], cfg["pick_place"]["table_height"]],
                                                  "quat": yaw_quat(np.radians(fx["rail_yaw_deg"]))}}})
    recipe = load_recipe(ROOT / cfg["recipe"]) if extra == "recipe" else None
    return _recipe_episode_class()(c, case, policy, orders, coworker, settings, recipe=recipe, **episode_kwargs)


def freeze_after_intervention(ep: PersistentEpisode, entry: dict) -> None:
    """Freeze the observation digest at the first decision after the coworker let go (the decision point)."""
    if ep.coworker and ep.coworker.log and "t_end" in ep.coworker.log[-1] and ep._hash_frozen is None:
        if entry["t"] >= ep.coworker.log[-1]["t_end"]:
            ep.freeze_digest()
            entry["observation_digest"] = ep.observation_digest()


def run(cfg: dict, spec: dict, method: str, keep_trace: bool = False) -> dict:
    ep = build(cfg, spec, method, on_decision=freeze_after_intervention)
    r = ep.run()
    r.update(case_id=spec["id"], layout=spec["layout"], intervention=spec["intervention"],
             robot_fault=spec.get("fault"), observation_digest=ep.observation_digest())
    r["method"] = method  # e.g. "goal_aware+recipe"
    r["success"] = bool(r["stable_goal_completion"] and r["forbidden_contact_steps"] == 0)
    if keep_trace:
        r["trace"] = ep.trace
    return r


def _run_star(args):
    return run(*args)


def row(r: dict) -> dict:
    cw = r["coworker"][0] if r["coworker"] else {}
    return {
        "case": r["case_id"], "layout": r["layout"], "intervention": r["intervention"], "method": r["method"],
        "robot_fault": json.dumps(r["robot_fault"]) if r["robot_fault"] else "",
        "intervention_effect": cw.get("effect", ""),
        "intervention_displacement_mm": round(cw["displacement_mm"], 2) if "displacement_mm" in cw else "",
        "arm_clearance_at_intervention_mm": round(cw["arm_object_clearance_mm"], 1) if cw else "",
        "final_order": r["final_order"], "stable_goal_completion": r["stable_goal_completion"],
        "final_distance_mm": round(r["final_distance_mm"], 2), "final_tilt_deg": round(r["final_tilt_deg"], 2),
        "harmful_left_uncorrected": r["harmful_left_uncorrected"], "pick_attempts": r["pick_attempts"],
        "unnecessary_pick_attempts": r["unnecessary_pick_attempts"], "failed_attempts": r["failed_attempts"],
        "forbidden_contact_steps": r["forbidden_contact_steps"],
        "robot_busy_sim_s": round(r["robot_busy_sim_s"], 2), "goal_satisfied_since_s": r["goal_satisfied_since_s"],
        "sim_time_s": round(r["sim_time_s"], 2), "wall_time_s": round(r["wall_time_s"], 2),
        "unrecoverable": r["unrecoverable"] or "",
        "attempt_methods": "; ".join(j.get("method", "ordinary") for j in r["jobs"]),
        "attempt_outcomes": "; ".join(f"{j['outcome']}" + (f" ({j['failure_stage']}: {j['failure_reason']})"
                                                           if j["outcome"] == "failed" else "") for j in r["jobs"]),
    }


def print_result(r: dict) -> None:
    print(f"{r['case_id']:<22} {r['method']:<17} "
          + ("STABLE GOAL" if r["stable_goal_completion"] else "goal NOT met")
          + f"  final {r['final_distance_mm']:6.2f} mm from {r['final_order']}, attempts {r['pick_attempts']} "
            f"(unnecessary {r['unnecessary_pick_attempts']}, failed {r['failed_attempts']}), forbidden "
            f"{r['forbidden_contact_steps']}, busy {r['robot_busy_sim_s']:.1f} s, wall {r['wall_time_s']:.1f} s",
          flush=True)
    for c in r["coworker"]:
        print(f"    coworker {c['kind']} at t={c['t_start']:.2f} s: displaced {c.get('displacement_mm', float('nan')):.1f} mm,"
              f" effect {c.get('effect')}, arm clearance {c['arm_object_clearance_mm']:.0f} mm")
    for d in r["decisions"]:
        print(f"    t={d['t']:6.2f} s  {d['decision']:<10} {d['reason']}")
    for j in r["jobs"]:
        extra = "" if j["outcome"] == "success" else f": {j['failure_stage']}: {j['failure_reason']}"
        print(f"    attempt {j['index']} ({j.get('method', 'ordinary')}) t={j['t_start']:.1f}-{j['t_end']:.1f} s -> {j['outcome']}{extra}"
              f" (placement error {j['metrics'].get('placement_error_mm', float('nan')):.2f} mm)")


def summarize(results: list[dict]) -> list[dict]:
    out = []
    for m in sorted({r["method"] for r in results}):
        rs = [r for r in results if r["method"] == m]
        harmful = [r for r in rs if r["harmful_changes"]]
        out.append({
            "method": m, "episodes": len(rs),
            "stable_goal_completion": f"{sum(r['stable_goal_completion'] for r in rs)}/{len(rs)}",
            "harmful_changes_left_uncorrected": f"{sum(r['harmful_left_uncorrected'] for r in harmful)}/{len(harmful)}",
            "unnecessary_pick_attempts": sum(r["unnecessary_pick_attempts"] for r in rs),
            "pick_attempts": sum(r["pick_attempts"] for r in rs),
            "failed_attempts": sum(r["failed_attempts"] for r in rs),
            "episodes_with_forbidden_contacts": sum(1 for r in rs if r["forbidden_contact_steps"]),
            "robot_busy_sim_s_total": round(sum(r["robot_busy_sim_s"] for r in rs), 1),
            "sim_time_s_total": round(sum(r["sim_time_s"] for r in rs), 1),
            "wall_time_s_total": round(sum(r["wall_time_s"] for r in rs), 1),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--demo", action="store_true", help="L1: order A vs order B on the same move, + harmful repair")
    ap.add_argument("--case", action="append", help="case id, e.g. L1:harmful (repeatable)")
    ap.add_argument("--method", action="append", help=f"{sorted(POLICIES)}, optionally +recipe (fixture scenes)")
    ap.add_argument("--batch", action="store_true", help="every case x every method")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--output", default=None, help="output folder (default results/v0.8/recovery[/demo])")
    args = ap.parse_args()

    cfg = load_config(args.config)
    specs = {s["id"]: s for s in case_list(cfg)}
    methods = args.method or list(cfg["methods"])
    if args.demo:
        chosen, methods = ["L1:order_A", "L1:order_B", "L1:harmful", "L1:acceptable"], args.method or ["goal_aware"]
    elif args.batch:
        chosen = list(specs)
    elif args.case:
        missing = [c for c in args.case if c not in specs]
        if missing:
            sys.exit(f"unknown case(s) {missing}; known: {sorted(specs)}")
        chosen = args.case
    else:
        sys.exit("give --demo, --batch or --case")
    out = Path(args.output) if args.output else ((OUT_RAIL if "fixture" in cfg else OUT) / ("demo" if args.demo else ""))
    out.mkdir(parents=True, exist_ok=True)
    work = [(cfg, specs[c], m) for c in chosen for m in methods]
    print(f"{len(chosen)} distinct cases x {len(methods)} methods = {len(work)} episodes "
          f"(window {cfg['recovery']['horizon']:.0f} s each)", flush=True)
    t0 = time.perf_counter()
    results = []
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            for r in pool.map(_run_star, work):
                results.append(r)
                print_result(r)
    else:
        for w in work:
            r = run(*w)
            results.append(r)
            print_result(r)
    if args.demo:
        a = next(r for r in results if r["case_id"] == "L1:order_A")
        b = next(r for r in results if r["case_id"] == "L1:order_B")
        same = a["observation_digest"] == b["observation_digest"]
        print(f"\nA/B demo: observations up to the decision point identical: {same} "
              f"({a['observation_digest'][:16]} vs {b['observation_digest'][:16]})")
        print(f"  order A -> {'restored to A' if a['pick_attempts'] > 1 else 'left at B'}; "
              f"order B -> {'restored to A' if b['pick_attempts'] > 1 else 'accepted at B'}")
    summary = summarize(results)
    print("\nsummary (" + f"{len(chosen)} distinct cases, {time.perf_counter() - t0:.0f} s wall):")
    for s in summary:
        print("  " + ", ".join(f"{k} {v}" for k, v in s.items()))
    (out / "results.json").write_text(json.dumps({"config": args.config, "cases": len(chosen), "methods": methods,
                                                  "summary": summary, "episodes": results}, indent=1, default=float))
    rows = [row(r) for r in results]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'results.json'} and {out / 'results.csv'}")


if __name__ == "__main__":
    main()

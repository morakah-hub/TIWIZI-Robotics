r"""Manipulation skill discovery next to a fixed rail (v0.8 milestone 2).

    .\.venv\Scripts\python.exe skill_discovery.py challenge     # sweep layouts, positive control, dev + held-out cases
    .\.venv\Scripts\python.exe skill_discovery.py feasibility   # hand-designed slide on the dev cases (NOT used by the search)
    .\.venv\Scripts\python.exe skill_discovery.py discover --jobs 2   # seeded search -> results\v0.8\skills\recipe.json
    .\.venv\Scripts\python.exe skill_discovery.py evaluate --jobs 2   # frozen recipe (fresh process) vs baselines, held out
    .\.venv\Scripts\python.exe skill_discovery.py replay --setup dev_1 --recipe results\v0.8\skills\recipe.json

Every candidate is executed in its own fresh MuJoCo episode of the setup (deterministic start; the start
state digest is compared with the reference), with the v0.6 controller, planner, collision checker, contact
monitor and placement criteria. Outputs go to results/v0.8/skills/ (git-ignored): challenge.json,
heldout.json (frozen before the search), trials.jsonl (every tested sequence, including rejected and
failed ones), recipe.json, evaluation.json/.csv.
"""

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from simulation.runner import load_config
from simulation.skills import FACES, Setup, SkillEpisode, load_recipe, rollout, save_recipe

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "skills.yaml"
OUT = ROOT / "results" / "v0.8" / "skills"


# ---------------------------------------------------------------------------------------------- helpers


def setup_from_dict(d: dict) -> Setup:
    return Setup(**{k: (tuple(v) if k in ("rail_center", "box_center", "goal") else v) for k, v in d.items()})


def setup_dict(s: Setup) -> dict:
    return asdict(s)


def _rollout_star(args):
    cfg, setup_d, cand, ref = args
    try:
        return rollout(cfg, setup_from_dict(setup_d), cand, ref)
    except Exception as exc:  # a crash is an outcome too (recorded, scored 0)
        return {"setup": setup_d["name"], "candidate": cand, "success": False, "failure_stage": "exception",
                "failure_reason": repr(exc), "forbidden_contact_steps": 0, "n_slides": len(cand.get("slides", [])),
                "sim_time_s": 0.0, "wall_time_s": 0.0, "score": 0.0, "slides": []}


def run_many(cfg, jobs: int, work: list[tuple]) -> list[dict]:
    if jobs > 1 and len(work) > 1:
        with ProcessPoolExecutor(jobs) as pool:
            return list(pool.map(_rollout_star, work))
    return [_rollout_star(w) for w in work]


def failure_kind(r: dict) -> str:
    """Classify an outcome: success / planner_timeout / geometric (collision or clearance) / kinematic /
    physical (measured failure) / contact (forbidden contacts) / exception."""
    if r.get("success"):
        return "success"
    if r.get("forbidden_contact_steps"):
        return "contact"
    why = r.get("failure_reason") or ""
    if "planning failed (timeout)" in why or "(timeout)" in why:
        return "planner_timeout"
    if "not collision-free" in why or "planning failed" in why:
        return "geometric"
    if "infeasible" in why:
        return "kinematic"
    if r.get("failure_stage") == "exception":
        return "exception"
    return "physical"


def shaped_score(r: dict) -> float:
    """skills.score() plus a small near-miss term for candidates whose straight-line motion the collision
    checker rejected: the worst (distance - required distance) over the violated pairs along the line,
    mapped from [-40, 0] mm to [0, 10] (slides) or [0, 5] (grasp descent). Never above the partial credit
    of an executed slide (>= 0 only when something was executed without forbidden contacts)."""
    s = float(r.get("score", 0.0))
    if s <= 0.0 and not r.get("forbidden_contact_steps") and r.get("rejections"):
        rej = r["rejections"][-1]
        w = 10.0 if rej["phase"].startswith("slide") else 5.0
        s = w * float(np.clip(1.0 + rej["worst_violation_mm"] / 40.0, 0.0, 1.0))
    return s


def describe(c: dict) -> str:
    parts = [f"{s['face']}@{'far-edge' if s.get('contact') == 'far_edge' else format(1e3 * s['contact_offset'], '+.0f') + 'mm'} x{1e3 * s['distance']:.0f}mm "
             f"{s.get('hand', 'along_face')[:5]} h{1e3 * s.get('height', 0.028):.0f}" for s in c.get("slides", [])]
    return " -> ".join(parts + [f"grasp {c.get('grasp_yaw_rel_deg', 0.0):+.0f}deg"])


# ---------------------------------------------------------------------------------------------- challenge


def cmd_challenge(cfg: dict, args) -> None:
    ch = cfg["challenge"]
    rng = np.random.default_rng(int(ch["seed"]))
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    for k in range(int(ch["samples"])):
        c = ch["rail_centers"][rng.integers(len(ch["rail_centers"]))]
        s = Setup.relative(f"sweep_{k:02d}", c, float(rng.choice(ch["rail_yaw_deg"])),
                           1e-3 * rng.uniform(*ch["gap_mm"]), 1e-3 * rng.uniform(*ch["along_mm"]), ch["goal"],
                           box_yaw_rel_deg=float(rng.choice(ch["box_yaw_rel_deg"])), side=int(rng.choice(ch["side"])),
                           seed=k)
        samples.append(s)
    open_table = Setup.relative("open_table", (0.50, 0.15), 0.0, 0.25, 0.0, ch["goal"], seed=100, tags=["control"])
    print(f"layout sweep: {len(samples)} seeded samples (seed {ch['seed']}), static grasp checks (no physics)")
    rows = []
    for s in samples + [open_table]:
        ep = SkillEpisode(cfg, s)
        checks = [ep.grasp_check(float(y)) for y in ch["yaw_sweep_deg"]]
        stock = checks[0]
        rows.append({"setup": setup_dict(s), "stock": stock, "yaw_checks": checks,
                     "yaw_sweep_feasible": [c["yaw_rel_deg"] for c in checks if c["feasible"]]})
        print(f"  {s.name:<10} rail yaw {s.rail_yaw_deg:5.1f}  box rel {s.box_yaw_deg - s.rail_yaw_deg:5.1f} deg  "
              f"gap {s.gap_mm:5.1f} mm  along {s.along_mm:+5.1f} mm  side {s.side:+d}:  stock "
              f"{'OK ' if stock['feasible'] else 'NO '} ({stock.get('kind') or '-'}, clearance "
              f"{stock.get('clearance_to_fixture_mm', float('nan')):5.1f} mm)  yaw sweep ok at "
              f"{rows[-1]['yaw_sweep_feasible'] or 'none'}", flush=True)
    failing = [r for r in rows[:-1] if not r["stock"]["feasible"]]
    hard = [r for r in failing if not r["yaw_sweep_feasible"]]
    kinds = {}
    for r in rows[:-1]:
        for c in r["yaw_checks"]:
            if not c["feasible"]:
                kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(f"stock grasp fails on {len(failing)}/{len(samples)}; the yaw sweep also fails on {len(hard)}; "
          f"rejections by kind (all yaws): {kinds}")
    # Development cases: the first samples (sweep order) where the stock grasp AND every swept yaw fail.
    dev = [setup_from_dict(r["setup"]) for r in hard[:int(args.dev)]]
    for i, s in enumerate(dev):
        s.name, s.tags = f"dev_{i + 1}", ["dev", f"from {s.name}"]
    # Positive control and the first dev case by actual execution of the stock grasp (failing phase logged).
    executed = []
    for s in [open_table] + dev[:1]:
        r = rollout(cfg, s, {"slides": [], "grasp_yaw_rel_deg": 0.0})
        executed.append({"setup": s.name, "success": r["success"], "failure_stage": r["failure_stage"],
                         "failure_reason": r["failure_reason"], "kind": failure_kind(r),
                         "placement_error_mm": r["placement_error_mm"], "forbidden_contact_steps": r["forbidden_contact_steps"]})
        print(f"  executed stock grasp on {s.name}: "
              + ("SUCCESS" if r["success"] else f"FAIL at {r['failure_stage']}: {r['failure_reason']}"))
    # Held-out cases, frozen now (before any search): translated, mirrored, opposite side, rotated, easy.
    heldout = derive_heldout(cfg, dev[0], "ho", 200) if dev else []
    frozen = {"dev": [setup_dict(s) for s in dev], "heldout": [setup_dict(s) for s in heldout]}
    frozen["sha256"] = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    (OUT / "challenge.json").write_text(json.dumps({"sweep": rows, "executed": executed, "rejections_by_kind": kinds,
                                                    **frozen}, indent=1, default=float))
    (OUT / "heldout.json").write_text(json.dumps(frozen, indent=1, default=float))
    print(f"dev cases: {[s.name + ' (' + s.tags[1] + ')' for s in dev]}")
    print(f"held-out cases frozen ({frozen['sha256'][:12]}): {[h.name for h in heldout]}")
    print(f"wrote {OUT / 'challenge.json'} and {OUT / 'heldout.json'}")


def derive_heldout(cfg: dict, d: Setup, prefix: str, seed0: int) -> list[Setup]:
    """Fixed transformation rules applied to a development case: translated, mirrored (other rail end),
    opposite side, rail rotated 30 deg, 1 mm tighter, an easy 40 mm gap and an open-table case."""
    ch = cfg["challenge"]
    rel = d.box_yaw_deg - d.rail_yaw_deg
    g, a = 1e-3 * d.gap_mm, 1e-3 * d.along_mm
    out: list[Setup] = []
    mk = lambda name, c, yaw, gap, along, side, tags: Setup.relative(f"{prefix}_{name}", c, yaw, gap, along, ch["goal"],
                                                                      rel, side, seed0 + len(out), tags=tags)
    for spec in (("translated", (d.rail_center[0] - 0.05, d.rail_center[1] + 0.05), d.rail_yaw_deg, g, a, d.side, ["translated"]),
                 ("mirrored_end", d.rail_center, d.rail_yaw_deg, g, -a, d.side, ["mirrored (other rail end)"]),
                 ("opposite_side", (d.rail_center[0], d.rail_center[1] + 0.06 * d.side), d.rail_yaw_deg, g, a, -d.side,
                  ["opposite side of the rail"]),
                 ("rotated", d.rail_center, d.rail_yaw_deg + 30.0, g, a, d.side, ["rail rotated 30 deg"]),
                 ("tighter", d.rail_center, d.rail_yaw_deg, max(0.001, g - 0.001), a + 0.01, d.side, ["1 mm tighter, 10 mm along"]),
                 ("easy", d.rail_center, d.rail_yaw_deg, 0.04, a, d.side, ["easy: 40 mm gap"]),
                 ("open_table", (0.52, 0.10), 0.0, 0.25, 0.0, 1, ["easy: open table"])):
        out.append(mk(*spec))
    for h in out:
        ep = SkillEpisode(cfg, h)
        ok = [y for y in ch["yaw_sweep_deg"] if ep.grasp_check(float(y))["feasible"]]
        h.tags.append(f"static yaw sweep feasible at {ok or 'none'}")
    return out


def load_frozen() -> dict:
    f = json.loads((OUT / "heldout.json").read_text())
    check = {k: f[k] for k in ("dev", "heldout")}
    if hashlib.sha256(json.dumps(check, sort_keys=True).encode()).hexdigest() != f["sha256"]:
        raise SystemExit("heldout.json was modified after it was frozen")
    return f


# ---------------------------------------------------------------------------------------------- feasibility


HAND_DESIGNED = {"slides": [{"kind": "slide", "face": "-u", "contact_offset": 0.025, "distance": 0.12,
                             "hand": "along_face", "height": 0.028}], "grasp_yaw_rel_deg": 90.0}


def cmd_feasibility(cfg: dict, args) -> None:
    """Hand-designed slide on each dev case: shows a solution exists. Never enters the search."""
    f = load_frozen()
    work = [(cfg, d, HAND_DESIGNED, None) for d in f["dev"]]
    res = run_many(cfg, args.jobs, work)
    for r in res:
        print(f"  {r['setup']}: {describe(HAND_DESIGNED)} -> "
              + ("SUCCESS" if r["success"] else f"FAIL at {r['failure_stage']}: {r['failure_reason']}")
              + f", placement {r.get('placement_error_mm')}, forbidden {r['forbidden_contact_steps']}")
    (OUT / "feasibility.json").write_text(json.dumps({"note": "hand-designed; excluded from candidate selection",
                                                      "candidate": HAND_DESIGNED, "results": res}, indent=1, default=float))


# ---------------------------------------------------------------------------------------------- search


def structure(c: dict) -> tuple:
    return tuple((s["face"], s.get("hand", "along_face"), s.get("contact", "free")) for s in c.get("slides", []))


def sample_slide(rng, sc: dict) -> dict:
    return {"kind": "slide", "face": str(rng.choice(FACES)), "contact_offset": float(rng.uniform(*sc["contact_offset"])),
            "distance": float(rng.uniform(*sc["distance"])), "hand": str(rng.choice(sc["hands"])),
            "height": float(rng.uniform(*sc["height"]))}


def sample_far_edge(rng, sc: dict) -> dict:
    """The maneuver added from the failure logs (see configs/skills.yaml search.far_edge)."""
    fe = sc["far_edge"]
    return {"kind": "slide", "maneuver": "far_edge", "face": str(rng.choice(["+u", "-u"])), "contact": "far_edge",
            "edge_margin": float(fe["edge_margin"]), "contact_offset": 0.0, "hand": "along_face",
            "distance": float(rng.uniform(*sc["distance"])), "height": float(rng.uniform(*sc["height"]))}


def sample_candidate(rng, sc: dict) -> dict:
    n = int(rng.choice(np.arange(sc["max_slides"] + 1), p=sc["slide_count_weights"]))
    pick = lambda: (sample_far_edge(rng, sc) if rng.random() < float(sc.get("far_edge", {}).get("probability", 0.0))
                    else sample_slide(rng, sc))
    return {"slides": [pick() for _ in range(n)],
            "grasp_yaw_rel_deg": float(rng.choice(sc["grasp_yaw_rel_deg"])), "origin": "sample"}


def refine(rng, cand: dict, sc: dict, parent: int) -> dict:
    sig = sc["refine_sigma"]
    c = copy.deepcopy(cand)
    for s in c["slides"]:
        if s.get("contact") != "far_edge":
            s["contact_offset"] = float(np.clip(s["contact_offset"] + rng.normal(0, sig["contact_offset"]), *sc["contact_offset"]))
        s["distance"] = float(np.clip(s["distance"] + rng.normal(0, sig["distance"]), *sc["distance"]))
        s["height"] = float(np.clip(s["height"] + rng.normal(0, sig["height"]), *sc["height"]))
    if rng.random() < sig.get("yaw_switch", 0.25):
        c["grasp_yaw_rel_deg"] = float(rng.choice(sc["grasp_yaw_rel_deg"]))
    if c["slides"] and rng.random() < sig.get("drop_last", 0.0):  # structure mutation: one preparatory move fewer
        c["slides"].pop()
    c["origin"] = f"refine of #{parent}"
    return c


def search_setup(cfg: dict, setup_d: dict, args, log) -> dict:
    sc = cfg["search"]
    rng = np.random.default_rng(int(args.seed) + 1000 * int(setup_d["seed"]))
    ref = SkillEpisode(cfg, setup_from_dict(setup_d)).start_digest()
    trials: list[dict] = []

    def evaluate(cands, stage):
        res = run_many(cfg, args.jobs, [(cfg, setup_d, c, ref) for c in cands])
        for c, r in zip(cands, res):
            r["trial"] = len(trials)
            r["stage"] = stage
            r["kind"] = failure_kind(r)
            r["shaped_score"] = shaped_score(r)
            trials.append(r)
            log.write(json.dumps(r, default=float) + "\n")
            log.flush()
            print(f"    #{r['trial']:<3} {stage:<8} {describe(c):<70} -> {r['kind']:<15} "
                  f"score {r['shaped_score']:7.1f}"
                  + (f"  ({(r['failure_stage'] or '')}: {(r['failure_reason'] or '')[:60]})" if not r["success"] else
                     f"  placement {r['placement_error_mm']:.2f} mm, {r['sim_time_s']:.1f} s"), flush=True)
            if r.get("start_state_matches") is False:
                raise SystemExit(f"start state of trial {r['trial']} differs from the reference")

    evaluate([sample_candidate(rng, sc) for _ in range(int(args.candidates or sc["candidates"]))], "sample")
    for rnd in range(int(sc["refine_rounds"])):
        ranked = sorted(trials, key=lambda r: (-r["shaped_score"], -r["trial"]))  # ties: the most recent first
        if sc.get("refine_diverse", False):  # the best candidate of each distinct structure (faces x hands)
            seen, top = set(), []
            for t in ranked:
                sig = structure(t["candidate"])
                if sig not in seen:
                    seen.add(sig)
                    top.append(t)
                if len(top) == int(sc["refine_top"]):
                    break
        else:
            top = ranked[:int(sc["refine_top"])]
        top = [t for t in top if t["shaped_score"] > 0]
        if not top:
            print("    no candidate earned any score; nothing to refine")
            break
        evaluate([refine(rng, t["candidate"], sc, t["trial"]) for t in top for _ in range(int(sc["refine_each"]))],
                 f"refine{rnd + 1}")
    best = max(trials, key=lambda r: (r["shaped_score"], -r["trial"]))
    return {"setup": setup_d["name"], "trials": len(trials), "best": best,
            "successes": sum(1 for t in trials if t["success"] and not t["forbidden_contact_steps"]),
            "by_kind": {k: sum(1 for t in trials if t["kind"] == k) for k in sorted({t["kind"] for t in trials})}}


def cmd_discover(cfg: dict, args) -> None:
    f = load_frozen()
    if not f["dev"]:
        raise SystemExit("no development case: run `challenge` first")
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summaries = []
    with open(OUT / "trials.jsonl", "w") as log:
        for d in f["dev"]:
            print(f"search on {d['name']} (seed {args.seed}, {args.candidates or cfg['search']['candidates']} samples "
                  f"+ {cfg['search']['refine_rounds']} x {cfg['search']['refine_top']} x {cfg['search']['refine_each']} refinements)")
            summaries.append(search_setup(cfg, d, args, log))
    # Cross-check the best candidate of each dev search on every dev case; pick the recipe that solves most.
    finalists = [s["best"]["candidate"] for s in summaries if s["best"]["success"]]
    if not finalists:
        print("no candidate produced a full valid placement on any development case")
        closest = max((s["best"] for s in summaries), key=lambda r: r["shaped_score"])
        (OUT / "discovery.json").write_text(json.dumps({"summaries": summaries, "recipe": None,
                                                        "closest": closest}, indent=1, default=float))
        print(f"closest: {describe(closest['candidate'])} -> {closest['failure_stage']}: {closest['failure_reason']}")
        return
    cross = []
    for c in finalists:
        res = run_many(cfg, args.jobs, [(cfg, d, c, None) for d in f["dev"]])
        cross.append({"candidate": c, "dev_successes": sum(1 for r in res if r["success"]),
                      "mean_sim_time_s": float(np.mean([r["sim_time_s"] for r in res])),
                      "results": [{k: r[k] for k in ("setup", "success", "failure_stage", "failure_reason",
                                                     "placement_error_mm")} for r in res]})
    win = max(cross, key=lambda x: (x["dev_successes"], -len(x["candidate"]["slides"]), -x["mean_sim_time_s"]))
    total_trials = sum(s["trials"] for s in summaries) + len(finalists) * len(f["dev"])
    meta = {"discovery_seed": int(args.seed), "discovered_on": [d["name"] for d in f["dev"]],
            "dev_successes": f"{win['dev_successes']}/{len(f['dev'])}", "discovery_trials": total_trials,
            "heldout_sha256": f["sha256"], "summary": describe(win["candidate"])}
    recipe = save_recipe(OUT / "recipe.json", win["candidate"], meta)
    (OUT / "discovery.json").write_text(json.dumps({"summaries": summaries, "cross_check": cross, "recipe": recipe,
                                                    "wall_s": time.perf_counter() - t0}, indent=1, default=float))
    for s in summaries:
        print(f"{s['setup']}: {s['trials']} trials, {s['successes']} full placements, outcomes {s['by_kind']}")
    print(f"recipe: {meta['summary']} (dev {meta['dev_successes']}, {total_trials} trials, "
          f"{time.perf_counter() - t0:.0f} s wall) -> {OUT / 'recipe.json'}")


# ---------------------------------------------------------------------------------------------- evaluation


def yaw_sweep_candidate(cfg: dict, setup: Setup) -> tuple[dict, list]:
    ep = SkillEpisode(cfg, setup)
    checks = [ep.grasp_check(float(y)) for y in cfg["challenge"]["yaw_sweep_deg"]]
    ok = [c["yaw_rel_deg"] for c in checks if c["feasible"]]
    return {"slides": [], "grasp_yaw_rel_deg": float(ok[0] if ok else 0.0)}, checks


def nudge_candidate(cfg: dict, setup: Setup) -> dict:
    """One fixed nudge toward the goal: push the face whose inward direction points most toward the goal."""
    ep = SkillEpisode(cfg, setup)
    f = ep.fixture_frame()
    gdir = np.asarray(setup.goal) - np.asarray(setup.box_center)
    gdir = np.array([gdir @ f["u"], gdir @ f["v"]])
    pushes = {"+u": np.array([-1, 0]), "-u": np.array([1, 0]), "+v": np.array([0, -1]), "-v": np.array([0, 1])}
    face = max(pushes, key=lambda k: float(pushes[k] @ gdir))
    nd = cfg["nudge"]
    return {"slides": [{"kind": "slide", "face": face, "contact_offset": float(nd["contact_offset"]),
                        "distance": float(nd["distance"]), "hand": "along_face",
                        "height": float(cfg["skills"]["slide"]["ee_height"])}], "grasp_yaw_rel_deg": 0.0}


def cmd_evaluate(cfg: dict, args) -> None:
    f = load_frozen()
    recipe_path = Path(args.recipe or OUT / "recipe.json")
    recipe = json.loads(recipe_path.read_text())
    cand = load_recipe(recipe_path)  # discovery is off: the frozen file is executed as written
    if args.secondary:
        # Secondary set: the same transformation rules applied to another dev case, generated *after* discovery.
        base = setup_from_dict(next(x for x in f["dev"] if x["name"] == args.secondary))
        sec = [setup_dict(s) for s in derive_heldout(cfg, base, f"sec_{args.secondary}", 300)]
        (OUT / f"secondary_{args.secondary}.json").write_text(json.dumps(
            {"note": f"generated after discovery from {args.secondary} with the frozen set's transformation rules; "
                     "reported separately from the frozen held-out set", "setups": sec}, indent=1, default=float))
        setups = sec
    else:
        setups = [*f["heldout"], *(f["dev"] if args.include_dev else [])]
    work, meta = [], []
    for d in setups:
        s = setup_from_dict(d)
        ys, checks = yaw_sweep_candidate(cfg, s)
        methods = {"recipe": cand, "stock_grasp": {"slides": [], "grasp_yaw_rel_deg": 0.0}, "yaw_sweep": ys,
                   "nudge_then_grasp": nudge_candidate(cfg, s)}
        for name, c in methods.items():
            work.append((cfg, d, c, None))
            meta.append((d["name"], name, d.get("tags", [])))
    print(f"evaluating {len(setups)} held-out setups x 4 methods (recipe frozen from {recipe_path.name}: "
          f"{recipe.get('summary')})")
    res = run_many(cfg, args.jobs, work)
    rows = []
    for (setup, method, tags), r in zip(meta, res):
        r["kind"] = failure_kind(r)
        rows.append({"setup": setup, "method": method, "tags": "; ".join(tags), "candidate": describe(r["candidate"]),
                     "success": bool(r["success"] and not r["forbidden_contact_steps"]), "outcome": r["kind"],
                     "failure_stage": r["failure_stage"] or "", "failure_reason": (r["failure_reason"] or "")[:160],
                     "placement_error_mm": r.get("placement_error_mm"), "forbidden_contact_steps": r["forbidden_contact_steps"],
                     "sim_time_s": round(r["sim_time_s"], 2), "wall_time_s": round(r["wall_time_s"], 2)})
        print(f"  {setup:<17} {method:<17} {'SUCCESS' if rows[-1]['success'] else 'fail':<8} {r['kind']:<15} "
              f"{rows[-1]['candidate']:<55} {('' if r['success'] else (r['failure_stage'] or '') + ': ' + (r['failure_reason'] or '')[:70])}",
              flush=True)
    summary = {}
    for m in ("recipe", "stock_grasp", "yaw_sweep", "nudge_then_grasp"):
        rs = [x for x in rows if x["method"] == m]
        summary[m] = {"successes": f"{sum(x['success'] for x in rs)}/{len(rs)}",
                      "forbidden_contact_episodes": sum(1 for x in rs if x["forbidden_contact_steps"]),
                      "outcomes": {k: sum(1 for x in rs if x["outcome"] == k) for k in sorted({x["outcome"] for x in rs})}}
    summary["recipe"]["discovery_trials"] = recipe.get("discovery_trials")
    print("summary:")
    for m, s in summary.items():
        print(f"  {m:<17} {s}")
    tag = f"_secondary_{args.secondary}" if args.secondary else ""
    (OUT / f"evaluation{tag}.json").write_text(json.dumps({"recipe": recipe, "summary": summary, "rows": rows,
                                                          "episodes": res}, indent=1, default=float))
    with open(OUT / f"evaluation{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / f'evaluation{tag}.json'} and {OUT / f'evaluation{tag}.csv'}")


def cmd_replay(cfg: dict, args) -> None:
    f = load_frozen()
    d = next(x for x in f["dev"] + f["heldout"] if x["name"] == args.setup)
    cand = load_recipe(Path(args.recipe)) if args.recipe else {"slides": [], "grasp_yaw_rel_deg": 0.0}
    r = rollout(cfg, setup_from_dict(d), cand)
    print(json.dumps({k: r.get(k) for k in ("setup", "success", "failure_stage", "failure_reason", "placement_error_mm",
                                             "forbidden_contact_steps", "sim_time_s")}, default=float))
    for s in r["slides"]:
        print(f"  slide {s['action']['face']}: moved {s.get('moved_mm', 0):.1f} mm, goal distance "
              f"{s['goal_distance_before_mm']:.0f} -> {s.get('goal_distance_after_mm', 0):.0f} mm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["challenge", "feasibility", "discover", "evaluate", "replay"])
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None, help="search seed (default: search.seed)")
    ap.add_argument("--candidates", type=int, default=None, help="initial samples per dev setup")
    ap.add_argument("--dev", type=int, default=2, help="number of development cases (challenge)")
    ap.add_argument("--recipe", default=None)
    ap.add_argument("--setup", default=None)
    ap.add_argument("--include-dev", action="store_true", help="evaluate: also run the dev cases")
    ap.add_argument("--secondary", default=None, help="evaluate: post-discovery variants of this dev case (e.g. dev_2)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.seed is None:
        args.seed = int(cfg["search"]["seed"])
    {"challenge": cmd_challenge, "feasibility": cmd_feasibility, "discover": cmd_discover,
     "evaluate": cmd_evaluate, "replay": cmd_replay}[args.command](cfg, args)


if __name__ == "__main__":
    main()

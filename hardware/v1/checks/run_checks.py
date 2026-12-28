"""Geometry and layout checks on the CAD solids. Writes checks/results.json"""
import sys, pathlib, json, math, itertools
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]+[str(ROOT/d) for d in ("arm", "station", "calc")]
from station import *; import loads
def bb(w): b = w.val().BoundingBox() if w.solids().size() == 1 else cq.Compound.makeCompound(w.solids().vals()).BoundingBox(); return b
def vol(a, b):
    A, B = bb(a), bb(b)
    if A.xmin > B.xmax or B.xmin > A.xmax or A.ymin > B.ymax or B.ymin > A.ymax or A.zmin > B.zmax or B.zmin > A.zmax: return 0.0
    i = a.intersect(b); return sum(s.Volume() for s in i.solids().vals()) if i.solids().size() else 0.0
def clash(X, Y=None, tol=0.5):
    P = itertools.combinations(X.items(), 2) if Y is None else itertools.product(X.items(), Y.items()); return [(a, b, round(v, 1)) for (a, x), (b, y) in P if (v := vol(x[0], y[0])) > tol]
def low(b): return min((round(bb(w).zmin, 1), n) for n, (w, g, k) in b.items() if g in ("upper", "fore", "tool0", "tool", "jaw"))
if __name__ == "__main__":
    R = {}; one = {}
    A = dict(pick_250=(0, *ik(250, 25), 0, 30), pick_270=(0, *ik(270, 25), 0, 30), lift_270=(0, *ik(270, 125), 0, 30), place_160=(50, *ik(160, 25), 90, 30), jaws_open=(0, *ik(250, 25), 0, 70), jaws_12mm=(0, *ik(250, 25), 0, 12),
             extended=(0, 8, -8, 0, 0, 30), folded=(0, 100, -140, 0, 0, 30), wrist_down_limit=(0, 60, -30, -105, 0, 30), wrist_up_limit=(0, 70, -130, 72, 0, 30), roll_90=(0, *ik(250, 25), 90, 30), roll_150=(0, *ik(250, 25), -150, 30))
    for n, (*q, op) in A.items():
        b = build(*q, opening=op); one[n] = dict(q=[round(x, 1) for x in q], limits=in_limits(q[1:4]), overlaps=clash(b), lowest=low(b)); print(n, one[n], flush=True)
    R["single_arm"] = one
    path = [(250, z) for z in range(125, 24, -10)]+[(r, 125) for r in range(240, 159, -10)]+[(160, z) for z in range(125, 24, -10)]; Q = [ik(r, z) for r, z in path]
    R["path"] = dict(points=len(path), limits_ok=all(in_limits(q) for q in Q), margin_deg={j: round(min(min(q[i]-LIMITS[j][0], LIMITS[j][1]-q[i]) for q in Q), 1) for i, j in enumerate(("q2", "q3", "q4"))}, overlaps=[(p, c) for p, q in list(zip(path, Q))[::4] if (c := clash(build(0, *q)))]); print(R["path"], flush=True)
    # modules: every nest pocket, with the jaws open around the block; bin and hand-off pad
    st_ = workstation(1, frame=False); fixed = {k: v for k, v in st_.items() if v[1] in ("station", "parts") and k != "board"}; M = {}
    for i, (x, y) in enumerate(((-125, -175), (-75, -175), (-125, -125))):
        p = aim("S1", (x-1.5, y), 29, roll="square", op=38); arm = {n: (world(w, (-250, 0)), g, k) for n, (w, g, k) in build(*p["q"], opening=38).items()}; r = math.hypot(x+250, y)
        M[f"nest_{i}"] = dict(ok=p["ok"], r=round(r), overlaps=clash(arm, fixed), load=[c["design_pct"] for c in loads.case("", p["q"][1:4])])
    for n, xy, z in (("bin", (-100, 150), 70), ("transfer_pad", (0, -15), 30)):
        p = aim("S1", xy, z, roll="square", op=30); arm = {k: (world(w, (-250, 0)), g, kk) for k, (w, g, kk) in build(*p["q"]).items()}; M[n] = dict(ok=p["ok"], r=round(math.hypot(xy[0]+250, xy[1])), overlaps=clash(arm, {k: v for k, v in fixed.items() if k != "baton"}), load=[c["design_pct"] for c in loads.case("", p["q"][1:4])])
    R["modules_arm_a"] = M; print(M, flush=True)
    # two arms: hand-off, a pose that must collide, and the interlock half-width
    def pair(P):
        o = workstation(2, P, parts=False, frame=True); return {k: v for k, v in o.items() if k.startswith("arm_a")}, {k: v for k, v in o.items() if k.startswith("arm_b")}, {k: v for k, v in o.items() if v[1] in ("frame",)}
    H = handoff_poses(); a, b, f = pair(H); hx, hy, hz = FR["handoff_point"]["xyz"]; bat = {"baton": (cz(14.9, hz-50, hz+50, hx, hy), "p", "part")}
    R["handoff"] = dict(q={k: [round(x, 1) for x in v["q"]] for k, v in H.items()}, limits={k: v["ok"] for k, v in H.items()}, arm_arm=clash(a, b), arm_frame=clash({**a, **b}, f), baton_overlap=clash({**a, **b}, bat), load_50g={k: [c["design_pct"] for c in loads.case("", v["q"][1:4], 50)] for k, v in H.items()}); print(R["handoff"], flush=True)
    N = {"S1": aim("S1", (0, 0), 60), "S2": aim("S2", (0, 0), 60)}; a, b, f = pair(N); c = clash(a, b); R["negative_control"] = dict(case="both grippers sent to the board centre", detected=bool(c), pairs=len(c)); print(R["negative_control"])
    t = build(0, *ik(250, 25), 0, opening=70); ax = [(math.hypot(v.X-250, v.Y), n) for n, (w, g, k) in t.items() if g in ("tool", "jaw", "tool0") for v in w.vertices().vals()]; rt = max(ax); R["tool_radius_mm"] = [round(rt[0], 1), rt[1]]; hw = math.ceil((rt[0]+10)/5)*5; R["interlock_half_width_mm"] = hw
    S = {"S1": aim("S1", (-hw, 0), 60), "S2": aim("S2", (hw, 0), 60)}; a, b, f = pair(S); R["interlock_case"] = dict(x=hw, overlaps=clash(a, b)); print(R["tool_radius_mm"], R["interlock_case"])
    a, b, f = pair({"S1": dict(q=(0, 100, -8, 0, 0)), "S2": dict(q=(0, 100, -8, 0, 0))}); R["arms_straight_up_vs_frame"] = clash({**a, **b}, f); print(R["arms_straight_up_vs_frame"])
    m_board = 900*600*18*6.8e-7; R["board_mass_kg_at_680kgm3"] = round(m_board, 1); tip = load((8, -8, 0), "q2", masses())["static"]
    R["cables"] = dict(supplied_lead_mm=150, longest_run_mm=round(L1+2*30+40), chosen_mm=300)
    json.dump(R, open(ROOT/"checks/results.json", "w"), indent=1); print("done")

"""Joint loads with the gravity spring, over the working volume. Writes calc/loads.csv and calc/loads.json."""
import sys, csv, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from kin import *
def case(name, q, obj=OBJECT_G):
    ms = [(n, obj if n == "Object" else g, obj*.05 if n == "Object" else d, *r) for n, g, d, *r in masses()]; rows = []
    for j in ("q2", "q3", "q4"):
        L = load(q, j, ms); a = spring_torque(q[0])[0] if j == "q2" else 0.0; R = RATED[JOINT_SERVO[j]]; hold = L["static"]-a; des = abs(hold)+L["inertial"]+L["unc"]
        rows.append(dict(pose=name, joint=j, servo=JOINT_SERVO[j], object_g=obj, gravity_Nm=round(L["static"], 3), spring_Nm=round(a, 3), hold_Nm=round(hold, 3), accel_Nm=round(L["inertial"], 3), mass_err_Nm=round(L["unc"], 3), design_Nm=round(des, 3),
                         rated_Nm=round(R, 3), hold_pct=round(100*abs(hold)/R), design_pct=round(100*des/R)))
    return rows
P = [("pick 250 mm", ik(250, 25)), ("lift 250 mm", ik(250, 125)), ("pick 300 mm", ik(300, 25)), ("lift 300 mm", ik(300, 125)), ("place 180 mm", ik(180, 25)), ("full extension 470 mm", (8.0, -8.0, 0.0))]
if __name__ == "__main__":
    rows = [r for n, q in P for r in case(n, q)]
    with open(ROOT/"calc/loads.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for r in rows: print("%-24s %s %-8s gravity %.2f spring %.2f hold %.2f design %.2f  -> hold %3d%% design %3d%%" % (r["pose"], r["joint"], r["servo"], r["gravity_Nm"], r["spring_Nm"], r["hold_Nm"], r["design_Nm"], r["hold_pct"], r["design_pct"]))
    grid = [(r, z, ik(r, z)) for r in range(150, 331, 5) for z in range(25, 126, 25)]; grid = [g for g in grid if g[2] and in_limits(g[2])]
    S = {}
    for r in sorted({g[0] for g in grid}):
        c = [case("", q) for rr, z, q in grid if rr == r]; S[r] = (max(x[0]["design_pct"] for x in c), max(x[1]["design_pct"] for x in c))
    ok = [r for r in S if max(S[r]) <= 100*LIMIT_FRAC]; ms = masses(); emp = [m for m in ms if m[0] != "Object"]
    net = [(load(q, "q2", emp)["static"]-spring_torque(q[0])[0], r, z) for r, z, q in grid]; sp = [spring_torque(a) for a in range(0, 101)]
    nospring = lambda r: round(100*sum(load(ik(r, 25), "q2", ms).values())/RATED["STS3250"])
    alt = lambda srv, r: round(100*(sum(load(ik(r, 25), "q2", ms).values())-spring_torque(ik(r, 25)[0])[0])/RATED[srv])
    J = dict(tool_side_g=round(sum(m[1] for m in ms if m[3] == "tool" and m[0] != "Object")), moving_g_empty=round(sum(m[1] for m in emp)), reach_ok_mm=[min(ok), max(ok)], worst_pct_by_radius={str(k): v for k, v in S.items()},
        min_net_empty_Nm=[round(min(net)[0], 2), min(net)[1], min(net)[2]], spring_force_max_N=round(max(x[1] for x in sp), 1), spring_len_max=round(max(x[2] for x in sp), 1), spring_len_limit=SPRING_MAX_L,
        no_spring_design_pct={"250": nospring(250), "300": nospring(300)}, sts3215_with_spring_design_pct={"250": alt("STS3215", 250), "300": alt("STS3215", 300)})
    # horizontal-tool hand-off at 200 mm height: which object mass and tool pitch keep every joint under the rule
    H = []
    for pitch in (0, -30, -45, -90):
        for obj in (0, 50, 100):
            for r in (275,):
                q = ik(r, 180, pitch)
                if q: c = case("", q, obj); H.append(dict(pitch=pitch, object_g=obj, r=r, q=[round(x) for x in q], limits=in_limits(q), design_pct=[x["design_pct"] for x in c]))
    J["handoff"] = H; json.dump(J, open(ROOT/"calc/loads.json", "w"), indent=1); print(json.dumps({k: v for k, v in J.items() if k != "worst_pct_by_radius"}, indent=0)); print(S)

"""Backlash-to-grasp-centre budget, shoulder RMS torque over the cycle, gravity-spring limit, supply current."""
import sys, pathlib, json, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from kin import *
q = ik(R_TARGET, Z_GRASP); S, E, W, P = points(q); th = math.radians(BACKLASH_DEG); cnt = math.radians(COUNT_DEG)
arm = {"J1 yaw": P[0], "J2 shoulder": math.dist(S, P), "J3 elbow": math.dist(E, P), "J4 wrist": math.dist(W, P)}
bl = {k: v*th for k, v in arm.items()}; dz = {k: v*2*cnt for k, v in arm.items()}        # dead zone default +/-1 count -> 2-count band
R = {"arm_mm": {k: round(v, 1) for k, v in arm.items()}, "backlash_mm": {k: round(v, 2) for k, v in bl.items()}, "dead_zone_band_mm": {k: round(v, 2) for k, v in dz.items()}}
def vec(a, d): r = (P[0]-a[0], P[1]-a[1]); return (-r[1]*d, r[0]*d)
def span(parts):  # largest planar displacement if every listed joint sits at either end of its band
    pts = [(0, 0)]
    for a, d in parts: v = vec(a, d); pts = [p for x, y in pts for p in ((x, y), (x+v[0], y+v[1]))]
    return max(math.dist(a, b) for a in pts for b in pts)
R["all_joints_worst_mm"] = round(math.hypot(span([(S, th), (E, th), (W, th)]), bl["J1 yaw"]), 1)
R["gravity_seated_backlash_mm"] = round(math.hypot(span([(W, th)]), bl["J1 yaw"]), 1)
R["gravity_seated_plus_deadzone_mm"] = round(math.hypot(span([(W, th+2*cnt), (S, 2*cnt), (E, 2*cnt)]), (th+2*cnt)*P[0]), 1)
path = [(300, z) for z in range(25, 126, 5)]+[(r, 125) for r in range(300, 179, -5)]+[(180, z) for z in range(125, 24, -5)]
full = [joint_load(ik(r, z), "q2", MASSES)["static"] for r, z in path]; empty = [joint_load(ik(r, z), "q2", [m for m in MASSES if m[0] != "Object"])["static"] for r, z in path]
el = [joint_load(ik(r, z), "q3", MASSES)["static"] for r, z in path]
R["shoulder_rms_static_Nm"] = round(math.sqrt((sum(x*x for x in full)+sum(x*x for x in empty))/(2*len(path))), 2)
R["shoulder_min_static_empty_Nm"] = round(min(empty), 2); R["shoulder_max_static_Nm"] = round(max(full), 2)
R["elbow_min_static_empty_Nm"] = round(min(joint_load(ik(r, z), "q3", [m for m in MASSES if m[0] != "Object"])["static"] for r, z in path), 2)
R["spring_example"] = {"assist_Nm": 0.3, "pick_static_after_Nm": round(joint_load(q, "q2", MASSES)["static"]-0.3, 2), "pick_design_pct_after": round(100*(joint_load(q, "q2", MASSES)["design"]-0.3)/RATED["STS3250"])}
R["max_reach_design_ok_mm"] = max(r for r in range(180, 330) if ik(r, Z_GRASP) and joint_load(ik(r, Z_GRASP), "q2", MASSES)["design"] <= RATED["STS3250"])
R["max_reach_design_80pct_mm"] = max(r for r in range(120, 330) if ik(r, Z_GRASP) and joint_load(ik(r, Z_GRASP), "q2", MASSES)["design"] <= 0.8*RATED["STS3250"])
five = MASSES+[ROLL_MODULE]
def obj(m): return [(n, m if n == "Object" else g, 0 if n == "Object" and m == 0 else d, *rest) for n, g, d, *rest in five]
R["five_axis_object_g_at_300"] = next((m for m in range(100, -1, -5) if joint_load(q, "q2", obj(m))["design"] <= RATED["STS3250"]), None)
R["supply"] = {"sum_rated_A": round(1.4+4*0.9, 1), "sum_stall_A": round(4.2+4*2.7, 1), "supply_A": 8.5}
if __name__ == "__main__":
    json.dump(R, open(ROOT/"calc/positioning.json", "w"), indent=1); print(json.dumps(R, indent=1))

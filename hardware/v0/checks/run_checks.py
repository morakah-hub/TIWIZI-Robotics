"""Geometry checks on the CAD solids. Writes checks/results.json."""
import sys, pathlib, json, math, itertools
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"cad")]
from arm import *
def gap(a, b): return a.val().distance(b.val()) if a.solids().size() == 1 and b.solids().size() == 1 else min(x.distance(y) for x in a.solids().vals() for y in b.solids().vals())
def vol(a, b):
    i = a.intersect(b); return sum(s.Volume() for s in i.solids().vals()) if i.solids().size() else 0.0
TOUCH = {("base", "turret"), ("turret", "upper"), ("upper", "fore"), ("fore", "tool"), ("part", "tool")}   # groups joined at a horn or by the grasp
def pose_check(b):
    out = dict(overlaps=[], min_gap=(1e9, ""), table_clear=(1e9, ""))
    for (n1, (w1, g1, k1)), (n2, (w2, g2, k2)) in itertools.combinations(b.items(), 2):
        v = vol(w1, w2)
        if v > 0.5: out["overlaps"].append((n1, n2, round(v, 1)))
        if g1 == g2: continue
        if tuple(sorted((g1, g2))) not in {tuple(sorted(t)) for t in TOUCH}:
            g = gap(w1, w2)
            if g < out["min_gap"][0]: out["min_gap"] = (round(g, 1), f"{n1} / {n2}")
    for n, (w, g, k) in b.items():
        if g in ("upper", "fore", "tool"):
            z = w.val().BoundingBox().zmin
            if z < out["table_clear"][0]: out["table_clear"] = (round(z, 1), n)
    return out
if __name__ == "__main__":
    R = {}
    cases = {k: (v["yaw"], v["q"], v["part"]) for k, v in POSES.items()}
    cases["full_extension"] = (0, (0, 0, 0), None); cases["tight_fold_limit"] = (0, (115, -140, 60), None); cases["wrist_limit"] = (0, (60, -30, -110), None)
    for n, (yaw, q, part) in cases.items():
        r = pose_check(build(yaw, *q, part_at=part)); r["q"] = [yaw]+[round(x, 1) for x in q]; r["in_limits"] = in_limits(q); R[n] = r; print(n, r)
    # negative control: a pose that must collide (forearm driven down into the base), and open jaws around the part
    nc = pose_check(build(0, 80, -170, 0)); R["negative_control"] = dict(q=[0, 80, -170, 0], detected=bool(nc["overlaps"]), overlaps=nc["overlaps"][:4]); print("negative control", R["negative_control"])
    oj = pose_check(build(0, *POSES["pick_300"]["q"], opening=46, part_at=(R_TARGET, 0, 0))); R["open_jaws_around_part"] = oj; print("open jaws", oj)
    # straight-line path: descend, lift 100 mm, travel at height, lower; 5 mm steps, joint limits and table height only
    path = [(300, z) for z in range(125, 24, -5)]+[(r, 125) for r in range(300, 179, -5)]+[(180, z) for z in range(125, 24, -5)]
    qs = [ik(r, z) for r, z in path]; R["path_joint_limits"] = dict(points=len(path), ok=all(q and in_limits(q) for q in qs),
        margin_deg={j: round(min(min(q[i]-LIMITS[j][0], LIMITS[j][1]-q[i]) for q in qs), 1) for i, j in enumerate(("q2", "q3", "q4"))}); print(R["path_joint_limits"])
    bad = [];
    for (r, z), q in list(zip(path, qs))[::4]:
        p = pose_check(build(0, *q));
        if p["overlaps"]: bad.append((r, z, p["overlaps"]))
    R["path_solid_overlap"] = dict(poses=len(path[::4]), bad=bad); print(R["path_solid_overlap"])
    # printed mass from CAD volume, PETG 1.28 g/cm3 at 100 % and 60 % fill
    b = build(0, *POSES["pick_300"]["q"]); d = 1.28e-3
    R["cad_mass_g"] = {n: round(w.val().Volume()*d if w.solids().size() == 1 else sum(s.Volume() for s in w.solids().vals())*d, 0) for n, (w, g, k) in b.items() if k in ("printed", "interface")}
    print(R["cad_mass_g"])
    # tipping about the front edge of an unbolted base; base-side mass: aluminium plate, housing, yaw servo, bearing, turret, shoulder servo
    m_plate = BASE_PLATE[0]*BASE_PLATE[1]*BASE_PLATE[2]*2.70e-6; m_base = m_plate+0.055+0.05; m_tur = (R["cad_mass_g"]["turret"]+74.5)/1000; m_house = R["cad_mass_g"]["base_housing"]/1000
    hold = (m_base+m_house+m_tur)*G*0.090
    for n, q in (("pick_300", POSES["pick_300"]["q"]), ("full_extension", (0, 0, 0))):
        tip = sum(p[1]*G*(p[4]/1000-0.090) for p in mass_points(q, MASSES)); R["tipping_"+n] = dict(overturn_Nm=round(tip, 2), resist_Nm=round(hold, 2), ratio=round(hold/tip, 2)); print(n, R["tipping_"+n])
    alpha_yaw = 5.0; I = sum(p[1]*(p[4]/1000)**2 for p in mass_points(POSES["pick_300"]["q"], MASSES)); R["yaw_inertial_Nm"] = round(I*alpha_yaw, 2); print("yaw inertial", R["yaw_inertial_Nm"], "I", round(I, 4))
    # bolt load, 4 bolts on 150 mm square, full extension
    S0 = joint_load((0, 0, 0), "q2", MASSES)["design"]; R["bolt_tension_N"] = round(S0/(0.150*2), 1); print("bolt N", R["bolt_tension_N"])
    # cable loop across each joint: clips 45 mm either side of the axis, 20 mm off the centreline on the outside of the bend
    cab = {}
    for j, (lo, hi) in (("q2", LIMITS["q2"]), ("q3", LIMITS["q3"]), ("q4", LIMITS["q4"])):
        ch = []
        for t in range(int(lo), int(hi)+1, 5):
            t = math.radians(t); a = (-45, 20); c = (45*math.cos(t)-20*math.sin(t), 45*math.sin(t)+20*math.cos(t)); ch.append(math.hypot(a[0]-c[0], a[1]-c[1]))
        cab[j] = dict(longest_chord_mm=round(max(ch)), loop_length_mm=round(max(ch)*1.15))
    need = L1-90 + cab["q3"]["loop_length_mm"]+45; R["cable"] = dict(joints=cab, shoulder_to_elbow_lead_mm=round(L1-90+0.5*cab["q2"]["loop_length_mm"]+0.5*cab["q3"]["loop_length_mm"]+30), supplied_lead_mm=150); print(R["cable"])
    json.dump(R, open(ROOT/"checks/results.json", "w"), indent=1)

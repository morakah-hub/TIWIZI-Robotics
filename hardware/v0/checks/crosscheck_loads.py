"""Independent check of calc/loads.py: gravity torque from the CAD solids' own centres of mass instead of the hand-entered point masses.
Printed parts at 100 % PETG (1.28 g/cm3), so this should land slightly above the nominal estimate. Appends to checks/results.json."""
import sys, pathlib, json
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"cad")]
from arm import *
SERVO_G = {"elbow_servo": 55, "wrist_servo": 55, "grip_servo": 55}
def moment(q, about, groups, part):
    b = build(0, *q, part_at=part); t = m = 0
    for n, (w, g, k) in b.items():
        if g not in groups: continue
        for s in w.solids().vals():
            mass = (97 if n == "part" else SERVO_G[n] if n in SERVO_G else s.Volume()*1.28e-3)
            t += mass/1000*G*(s.Center().x-about)/1000; m += mass
    t += 0.045*G*(points(q)[1][0]-about)/1000 if "upper" in groups else 0     # bearings, screws, cables lumped at the elbow, as in params.py
    return round(t, 2), round(m)
out = {}
for n, q, part in (("pick_300", POSES["pick_300"]["q"], (R_TARGET, 0, 0)), ("full_extension", (0, 0, 0), None)):
    if part is None: part = (460, 0, 130)
    S, E, W, P = points(q); s, m = moment(q, S[0], ("upper", "fore", "tool", "part"), part); e, _ = moment(q, E[0], ("fore", "tool", "part"), part)
    a, b = joint_load(q, "q2", MASSES), joint_load(q, "q3", MASSES)
    out[n] = dict(shoulder_cad_Nm=s, shoulder_model_Nm=round(a["static"], 2), shoulder_model_max_Nm=round(a["static"]+a["unc_worst"], 2), elbow_cad_Nm=e, elbow_model_Nm=round(b["static"], 2)); print(n, out[n], "moving mass g", m)
f = ROOT/"checks/results.json"; R = json.load(open(f)); R["load_crosscheck"] = out; json.dump(R, open(f, "w"), indent=1)

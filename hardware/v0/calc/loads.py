"""Shoulder, elbow and wrist loads; 4/5/6-axis comparison. Writes calc/loads.csv and prints a summary."""
import sys, csv, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from kin import *
POSES = {"pick at 300 mm, tool down": ik(R_TARGET, Z_GRASP), "lifted 100 mm at 300 mm": ik(R_TARGET, Z_GRASP+Z_LIFT),
         "place at 180 mm, tool down": ik(180, Z_GRASP), "full extension, all straight (460 mm)": (0.0, 0.0, 0.0)}
def table(masses=MASSES, servo=JOINT_SERVO):
    rows = []
    for name, q in POSES.items():
        for j in ("q2", "q3", "q4"):
            L = joint_load(q, j, masses); s = servo[j]
            rows.append(dict(pose=name, joint=j, servo=s, static_Nm=L["static"], inertial_Nm=L["inertial"], mass_unc_worst_Nm=L["unc_worst"],
                mass_unc_rss_Nm=L["unc_rss"], design_Nm=L["design"], rated_Nm=RATED[s], static_pct_rated=100*L["static"]/RATED[s], design_pct_rated=100*L["design"]/RATED[s]))
    return rows
def layouts():
    out = []
    r2 = ("Second wrist axis (servo + bracket)", 75, 12, "tool", 20, "estimate")
    for n, extra in (("4-axis", []), ("5-axis (+roll)", [ROLL_MODULE]), ("6-axis (+roll, +2nd wrist)", [ROLL_MODULE, r2])):
        for pose in ("pick at 300 mm, tool down", "full extension, all straight (460 mm)"):
            L = joint_load(POSES[pose], "q2", MASSES+extra); out.append((n, pose, L["static"], L["design"], 100*L["static"]/RATED["STS3250"], 100*L["design"]/RATED["STS3250"]))
    return out
if __name__ == "__main__":
    rows = table()
    with open(ROOT/"calc/loads.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)
    for k, q in POSES.items(): print(f"{k:40s} q2,q3,q4 =", [round(x, 1) for x in q], "within limits:", in_limits(q))
    for r in rows: print(f"{r['pose'][:28]:28s} {r['joint']} {r['servo']} static {r['static_Nm']:.2f} inert {r['inertial_Nm']:.2f} unc ±{r['mass_unc_worst_Nm']:.2f} design {r['design_Nm']:.2f} rated {r['rated_Nm']:.2f} -> static {r['static_pct_rated']:.0f}% design {r['design_pct_rated']:.0f}%")
    print("\nshoulder static contributions, pick pose:"); [print(f"  {n:34s}{t:.3f}") for n, t in joint_load(POSES['pick at 300 mm, tool down'], 'q2', MASSES)["contrib"]]
    print("\nlayouts (shoulder STS3250):"); [print("  %-28s %-38s static %.2f design %.2f  %.0f%% / %.0f%%" % l) for l in layouts()]
    print("single STS3215 at shoulder, pick pose static %%: %.0f" % (100*joint_load(POSES['pick at 300 mm, tool down'],'q2',MASSES)['static']/RATED['STS3215']))
    m0 = [m for m in MASSES if m[0] != "Object"]
    lo = joint_load(POSES['pick at 300 mm, tool down'], 'q2', m0)
    print("pick pose, no object: static %.2f; object share %.2f" % (lo['static'], joint_load(POSES['pick at 300 mm, tool down'],'q2',MASSES)['static']-lo['static']))

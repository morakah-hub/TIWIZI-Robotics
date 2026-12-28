"""Can each servo and link actually be slid into place? Moves the part back along its fitting direction and looks for overlaps. Writes checks/insertion.json"""
import sys, pathlib, json; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"arm")]
from arm import *
def vol(a, b): i = a.intersect(b); return round(sum(s.Volume() for s in i.solids().vals()), 1) if i.solids().size() else 0.0
sh = servo().rotate((0, 0, 0), (0, 1, 0), -90).translate((X_SHOULDER, 0, H_SHOULDER)); L = lambda w, x: w.translate((x, 0, 0)); S = servo()
CASES = {"shoulder servo down into turret": (sh, turret(), (0, 0, 1)), "elbow servo into upper arm": (L(S, L1), upper(), (1, 0, 0)), "upper arm over shoulder horns": (upper(), S, (1, 0, 0)),
         "wrist servo into forearm": (L(S, L2), fore(), (1, 0, 0)), "forearm over elbow horns": (fore(), S, (1, 0, 0)), "yoke over wrist horns": (yoke(), S, (1, 0, 0)), "roll servo onto yoke": (roll_place(servo(idler=False)), yoke(), (1, 0, 0)),
         "gripper servo into gripper body": (grip_servo_place(S), gripper(), (0, 0, 1)), "moving jaw over gripper horns": (jaw(), grip_servo_place(S), (1, 0, 0)), "yaw servo onto tray": (S.rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0, Z_YS)), yaw_tray(), (0, 0, 1)),
         "turret into housing": (turret(), base_housing(), (0, 0, 1)), "tray with servo up into housing": (yaw_tray().union(S.rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0, Z_YS))), base_housing(), (0, 0, -1))}
R = {}
for n, (a, b, d) in CASES.items():
    R[n] = {f"{t} mm": v for t in (0, 1, 2, 4, 7, 11, 16, 22, 30, 40, 55, 75) if (v := vol(a.translate(tuple(t*c for c in d)), b)) > 0.5}; print(n, "->", R[n] or "clear", flush=True)
json.dump(R, open(ROOT/"checks/insertion.json", "w"), indent=1)

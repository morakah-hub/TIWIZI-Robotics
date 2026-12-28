"""Editable parametric assembly (CadQuery). PROPOSED, UNBUILT.
  python cad/arm.py            -> cad/step/*.step
Everything is placed from params.py; build(q1, q2, q3, q4) returns {name: (solid, group, kind)}.
Each member is drawn along local +X from its joint axis, joint axes along Y, then rotated into place.
Servo body is the 45.2 x 24.7 x 35 mm envelope; the shaft offset (10.2 mm from one end) must be checked against the vendor drawing.
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cadquery as cq
from kin import *
SHAFT = 10.2; SY = SERVO[2]/2; SZ = SERVO[1]/2           # shaft offset, half height along shaft, half width
T, TF = 5.0, 4.0                                         # plate thickness: upper arm, forearm
Y_IN, Y_OUT = 19.5, 26.5                                 # inner face of upper-arm/tool plates; inner face of forearm plates
HU, HF, HT = 17.0, 14.0, 11.0                            # half depth of upper arm, forearm, tool legs
FL = 46.0; FT = 6.0                                      # tool-interface plate size and thickness
JAW_TIP = 144.0                                          # wrist axis -> fingertip

def box(x0, x1, y0, y1, z0, z1): return cq.Workplane("XY").box(x1-x0, y1-y0, z1-z0, centered=False).translate((x0, y0, z0))
def cyl_y(r, y0, y1, x=0, z=0): return cq.Workplane("XZ", origin=(x, y0, z)).circle(r).extrude(-(y1-y0))
def both(f): return f(1).union(f(-1))
def yspan(a, b, s): return (a, b) if s > 0 else (-b, -a)
def servo():
    b = box(-(SERVO[0]-SHAFT), SHAFT, -SY, SY, -SZ, SZ)
    return b.union(cyl_y(10, SY, SY+2)).union(cyl_y(10, -SY-2, -SY))
def plate(s1, h, ya, yb, holes=()):
    def one(s):
        a, b = yspan(ya, yb, s); p = box(0, s1, a, b, -h, h).union(cyl_y(h, a, b))
        for x, r in holes: p = p.cut(cyl_y(r, a-1, b+1, x))
        return p
    return both(one)
HORN = [(0, 3.2)]

def base():
    bx, by, bt = BASE_PLATE                                  # 1/4 in plate: M6 holes on a 150 mm square
    p = cq.Workplane("XY").box(bx, by, bt, centered=(True, True, False)).faces(">Z").workplane().rect(150, 150, forConstruction=True).vertices().hole(6.5)
    h = box(-42, 42, -42, 42, bt, 70).cut(box(-37, 37, -37, 37, bt, 58))
    h = h.cut(cq.Workplane("XY", origin=(0, 0, 50)).circle(28).extrude(20)).cut(cq.Workplane("XY", origin=(0, 0, 63)).circle(32.5).extrude(8))
    h = h.cut(box(-43, -36, -8, 8, 12, 24))                                  # cable exit at the rear
    return p, h
def turret():
    d = cq.Workplane("XY", origin=(0, 0, 70.5)).circle(36).extrude(7.5).union(cq.Workplane("XY", origin=(0, 0, 56.5)).circle(25).extrude(14))
    d = d.cut(cq.Workplane("XY", origin=(0, 8, 50)).circle(6).extrude(30))    # bus cable passes beside the yaw axis
    b = box(-17, 17, -24, 24, 78, 113).cut(box(-12, 12, -19, 19, 84, 113))
    for a in (-17, 12.6): b = b.union(box(a, a+4.4, -17.4, 17.4, 113, 136))
    return d.union(b)
def upper():
    p = plate(152, HU, Y_IN, Y_IN+T, HORN)
    for s in (35, 85): p = p.cut(box(s, s+14, -60, 60, -8, 8)) if s == 35 else p.cut(box(s-8, s+10, -60, 60, -8, 8))
    for s in (57, 104): p = p.union(box(s, s+8, -Y_IN, Y_IN, -HU, -HU+6)).union(box(s, s+8, -Y_IN, Y_IN, HU-6, HU))
    return p.union(both(lambda s: box(132, 150, *yspan(SY, Y_IN, s), -11, 11)))
def fore():
    p = plate(152, HF, Y_OUT, Y_OUT+TF, HORN).union(both(lambda s: cyl_y(9, *yspan(SY+2, Y_OUT, s)).cut(cyl_y(3.2, *yspan(SY+2, Y_OUT, s)))))
    p = p.cut(box(26, 56, -60, 60, -8, 8)).cut(box(74, 104, -60, 60, -8, 8))
    for s in (61, 112): p = p.union(box(s, s+6, -Y_OUT, Y_OUT, -HF, -HF+5)).union(box(s, s+6, -Y_OUT, Y_OUT, HF-5, HF))
    return p.union(both(lambda s: box(132, 148, *yspan(SY, Y_OUT, s), -10, 10)))
def flange(x):
    f = box(x, x+FT, -FL/2, FL/2, -FL/2, FL/2).cut(cq.Workplane("YZ", origin=(x-1, 0, 0)).circle(7).extrude(FT+2))   # cable bore
    f = f.cut(cq.Workplane("YZ", origin=(x-1, 0, 0)).rect(32, 32, forConstruction=True).vertices().circle(1.7).extrude(FT+2))  # 4x M3 on 32 mm square
    return f.cut(cq.Workplane("YZ", origin=(x-1, 0, 0)).pushPoints([(-16, 0), (16, 0)]).circle(1.5).extrude(FT+2))            # 2x 3 mm dowels
def yoke():
    legs = plate(L_FLANGE-FT, HT, Y_IN, Y_IN+T-1.5, HORN)
    return legs.union(flange(L_FLANGE-FT))
def gripper(opening):
    x = L_FLANGE; g = {"grip_plate": flange(x), "grip_servo": box(x+FT, x+FT+35, -SERVO[0]/2, SERVO[0]/2, -SZ, SZ),
        "grip_palm": box(x+FT+35, x+FT+41, -20, 20, -34, 34)}
    j = lambda s: box(x+FT+41, JAW_TIP, -10, 10, *yspan(opening/2, opening/2+8, s))
    g["grip_jaws"] = both(j); return g

def build(q1=0, q2=0, q3=0, q4=0, opening=PART[0], part_at=None):
    S, E, W, _ = points((q2, q3, q4)); out = {}
    def put(w, a, o): return w.rotate((0, 0, 0), (0, 1, 0), -a).translate((o[0], 0, o[1])).rotate((0, 0, 0), (0, 0, 1), q1)
    def rot(w): return w.rotate((0, 0, 0), (0, 0, 1), q1)
    p, h = base(); out["base_plate"] = (p, "base", "plate"); out["base_housing"] = (h, "base", "printed")
    out["yaw_servo"] = (servo().rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0, 37)), "base", "servo")
    out["yaw_bearing"] = (cq.Workplane("XY", origin=(0, 0, 63)).circle(32.5).circle(25).extrude(7), "base", "bearing")
    out["turret"] = (rot(turret()), "turret", "printed"); out["shoulder_servo"] = (put(servo(), 90, S), "turret", "servo")
    out["upper_arm"] = (put(upper(), q2, S), "upper", "printed"); out["elbow_servo"] = (put(servo().translate((L1, 0, 0)), q2, S), "upper", "servo")
    a = q2+q3; out["forearm"] = (put(fore(), a, E), "fore", "printed"); out["wrist_servo"] = (put(servo().translate((L2, 0, 0)), a, E), "fore", "servo")
    a += q4; out["tool_yoke"] = (put(yoke(), a, W), "tool", "interface")
    for k, v in gripper(opening).items(): out[k] = (put(v, a, W), "tool", "interface" if k == "grip_plate" else "servo" if "servo" in k else "printed")
    if part_at is not None:
        r, yaw, z0 = part_at; out["part"] = (box(-PART[0]/2, PART[0]/2, -PART[1]/2, PART[1]/2, z0, z0+PART[2]).translate((r, 0, 0)).rotate((0, 0, 0), (0, 0, 1), yaw), "part", "part")
    return out
COL = {"plate": (.60, .66, .72), "printed": (.72, .81, .90), "servo": (.22, .26, .32), "bearing": (.85, .85, .88), "interface": (.80, .38, .14), "part": (.93, .73, .28)}
def assembly(b):
    A = cq.Assembly(name="TIWIZI_Hardware_v0_PROPOSED_UNBUILT")
    for n, (w, g, k) in b.items(): A.add(w, name=n, color=cq.Color(*COL[k]))
    return A
POSES = {"pick_300": dict(q=ik(R_TARGET, Z_GRASP), yaw=0, part=(R_TARGET, 0, 0)),
         "lift_300": dict(q=ik(R_TARGET, Z_GRASP+Z_LIFT), yaw=0, part=(R_TARGET, 0, Z_LIFT)),
         "place_180_yaw60": dict(q=ik(180, Z_GRASP), yaw=60, part=(180, 60, 0))}
if __name__ == "__main__":
    out = ROOT/"cad/step"; out.mkdir(exist_ok=True, parents=True)
    for n, p in POSES.items():
        assembly(build(p["yaw"], *p["q"], part_at=p["part"])).export(str(out/f"arm_{n}.step")); print("wrote", n)
    for n, w in dict(upper_arm=upper(), forearm=fore(), turret=turret(), base_housing=base()[1], tool_yoke=yoke(), tool_plate_blank=flange(0)).items():
        cq.exporters.export(w, str(out/f"part_{n}.step"))
    print("wrote 6 part files")

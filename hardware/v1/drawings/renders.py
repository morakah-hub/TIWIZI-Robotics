"""Shaded CAD views: overview pictures and the exploded assembly steps.  python drawings/renders.py [name ...] -> drawings/view_*.png, drawings/step_*.png"""
import sys, pathlib, math; ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"arm"), str(ROOT/"station")]
from station import *; from render import render
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "DejaVu Sans"; INK = "#1d2733"; D = ROOT/"drawings"
def bbc(w): b = cq.Compound.makeCompound(w.solids().vals()).BoundingBox(); return ((b.xmin+b.xmax)/2, (b.ymin+b.ymax)/2, (b.zmin+b.zmax)/2)
def picture(name, items, cam, labels=(), size=(1500, 1000), parallel=None, fs=21, lines=()):
    """items: {name: (solid, colour)}; labels: (text, item name or point, (x, y) of the text as a fraction of the picture)"""
    L = [(t, bbc(items[a][0]) if isinstance(a, str) else a, xy) for t, a, xy in labels]; tmp = f"/tmp/{name}.png"; flat = [p for ln in lines for p in ln]
    P = render([(w, c) for w, c in items.values()], tmp, cam, size, parallel, [p for _, p, _ in L]+flat); im = plt.imread(tmp)
    fig = plt.figure(figsize=(size[0]/100, size[1]/100), dpi=100); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(im); ax.axis("off"); ax.set_xlim(0, size[0]); ax.set_ylim(size[1], 0)
    for i in range(0, len(flat), 2): a, b = P[len(L)+i], P[len(L)+i+1]; ax.plot([a[0], b[0]], [a[1], b[1]], color="#8a5a2b", lw=1.4, ls=(0, (7, 4)))
    for (t, _, (fx, fy)), p in zip(L, P): ax.annotate(t, p, (fx*size[0], fy*size[1]), fontsize=fs, color=INK, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=1.2, shrinkB=0), bbox=dict(fc="white", ec="none", pad=2.5, alpha=.92)); ax.plot(*p, "o", ms=5, color=INK)
    fig.savefig(D/f"{name}.png", dpi=100); plt.close(fig)
col = lambda b: {n: (w, KIND[k]) for n, (w, g, k) in b.items()}
def mv(it, **d):
    for n, v in d.items(): it[n] = (it[n][0].translate(v), it[n][1])
    return it
pick = lambda it, *n: {k: it[k] for k in n}
def overview_1(): picture("view_station_1arm", col(workstation(1)), ((-1050, -1310, 850), (0, 10, 235), 36), size=(1700, 1150))
def overview_2(): picture("view_station_2arm", col(workstation(2)), ((900, -1400, 930), (0, 10, 235), 36), size=(1700, 1150))
def handoff():
    p = handoff_poses(); o = col(workstation(2, p, parts=False)); x, y, z = FR["handoff_point"]["xyz"]; o["baton"] = (cz(15, z-50, z+50, x, y), KIND["part"])
    picture("view_handoff", o, ((330, -1000, 540), (0, 60, 165), 32), size=(1500, 1050))
P0 = (90, -40, 0, 0)      # upper arm straight up, forearm folded, for the step pictures
def step_coupon(): picture("step_1_coupon", {"c": (fit_coupon(), KIND["module"])}, ((95, -190, 210), (95, 28, 0), 36), [("M3 insert holes\n3.9  4.0  4.1  4.2", (24, 52, 6), (.13, .10)), ("3 mm dowel\n3.0  3.1  3.2", (63, 52, 6), (.38, .07)), ("M2 clearance\n2.3  2.4  2.5", (96, 52, 6), (.60, .10)), ("Yaw-bearing seat, 65.1", (160, 63, 6), (.84, .08)), ("Servo horn holes", (18, 32, 6), (.09, .52)), ("Servo case slots\n31.9   32.1   32.3", (58, 3, 14), (.38, .93))], size=(1500, 800))
def step_base():
    b = pick(col(build()), "base_housing", "yaw_tray", "yaw_servo", "yaw_bearing"); mv(b, yaw_tray=(0, 0, -150), yaw_servo=(0, 0, -100), yaw_bearing=(0, 0, 45))
    picture("step_2_base", b, ((360, -470, 190), (0, 0, -12), 28), [("Yaw bearing 61810\npress in from above", "yaw_bearing", (.20, .13)), ("Base housing", (50, -42, 40), (.86, .33)), ("Yaw servo, ID 1\nhorn up", "yaw_servo", (.15, .66)), ("Yaw tray\n4x M2x6 into the servo\n4x M3x10 up into the housing", (30, -36, -138), (.78, .93))], size=(1300, 1250), lines=[((0, 0, -160), (0, 0, 130))])
def step_turret():
    b = pick(col(build(0, 90, -40)), "base_housing", "yaw_bearing", "turret", "spring_mast", "shoulder_servo"); mv(b, turret=(0, 0, 55), spring_mast=(-75, 0, 55), shoulder_servo=(0, 0, 150))
    picture("step_3_turret", b, ((-350, -550, 340), (0, 0, 155), 31), [("Shoulder servo, ID 2\nshaft at the top,\nslides down", "shoulder_servo", (.80, .13)), ("Spring mast\n4x M3x10 from behind", (-60, -10, 200), (.17, .22)), ("Turret\n4x M3x6 + centre screw\ninto the yaw horn first", (30, -21, 160), (.81, .50)), ("Base from step 2", (-20, -42, 35), (.16, .84))], size=(1300, 1250), lines=[((30, 0, 125), (30, 0, 330)), ((-75, 0, 205), (30, 0, 205))])
def step_upper():
    b = pick(col(build(0, 60, -40)), "base_housing", "turret", "spring_mast", "shoulder_servo", "upper_arm", "elbow_servo", "gravity_spring"); a = math.radians(60); u = (math.cos(a), 0, math.sin(a)); m = lambda d: tuple(d*x for x in u)
    mv(b, upper_arm=m(70), elbow_servo=m(140), gravity_spring=(-75, 0, 65)); picture("step_4_upper_arm", b, ((60, -860, 340), (90, 0, 215), 34), [("Elbow servo, ID 3\nslides in from the far end", "elbow_servo", (.83, .08)), ("Upper arm\n4x M3x6 per side\ninto the shoulder horns", (105, -20, 280), (.79, .44)), ("Gravity spring, fit it last\nM4x30 pin at the mast, M4x50 at the arm", "gravity_spring", (.24, .13)), ("Shoulder module", (30, -21, 100), (.80, .74))], size=(1500, 1150), lines=[(tuple(x+y for x, y in zip((30, 0, 150), m(20))), tuple(x+y for x, y in zip((30, 0, 150), m(330))))])
def member(names, t, q=(0, 0, 0)):
    S, E, W, _ = points(q); return pick(col(build(0, *q)), *names)
def step_fore():
    b = pick(col(build(0, 0, 0)), "upper_arm", "elbow_servo", "forearm", "wrist_servo"); mv(b, forearm=(85, 0, 0), wrist_servo=(165, 0, 0))
    picture("step_5_forearm", b, ((420, -620, 480), (290, 0, 150), 28), [("Upper arm with\nelbow servo", (110, -20, 160), (.13, .22)), ("Forearm\n4x M3x6 per side\ninto the elbow horns", (310, -20, 165), (.45, .13)), ("Wrist servo, ID 4\nslides in from the far end", "wrist_servo", (.80, .20))], size=(1600, 800), lines=[((150, 0, 150), (540, 0, 150))])
def step_wrist():
    b = pick(col(build(0, 0, 0)), "forearm", "wrist_servo", "wrist_yoke", "roll_servo", "tool_flange_a"); mv(b, wrist_yoke=(60, 0, 0), roll_servo=(110, 0, 0), tool_flange_a=(165, 0, 0))
    picture("step_6_wrist", b, ((580, -470, 420), (400, 0, 158), 26), [("Forearm", (230, -20, 165), (.10, .20)), ("Wrist yoke\n4x M3x6 per side, wrist horns", (405, -22, 152), (.30, .88)), ("Roll servo, ID 5\n4x M2x6 from the wrist side, first", "roll_servo", (.55, .10)), ("Tool flange A (stays on the arm)\n4x M3x6 + centre screw", "tool_flange_a", (.82, .84))], size=(1600, 900), lines=[((330, 0, 150), (580, 0, 150))])
def step_tool():
    b = pick(col(build(0, 0, 0, opening=45)), "tool_flange_a", "gripper_body", "gripper_servo", "moving_jaw", "cam_bracket", "wrist_camera"); mv(b, tool_flange_a=(-55, 0, 0), gripper_servo=(0, 0, 58), moving_jaw=(42, 0, 78), cam_bracket=(-34, 0, 50), wrist_camera=(-34, 0, 50))
    picture("step_7_gripper", b, ((560, -420, 330), (420, 0, 178), 25), [("Tool flange A", (345, -10, 135), (.10, .78)), ("Wrist camera on bracket\n2x M3x8, 4x M2x6", "wrist_camera", (.14, .16)), ("Gripper servo, ID 6", "gripper_servo", (.44, .05)), ("Moving jaw\n4x M3x6 per side", (478, 0, 258), (.86, .26)), ("Gripper body = tool plate + fixed jaw\n4x M3x10 from behind flange A, 2x 3 mm dowels", (440, -10, 130), (.66, .92))], size=(1500, 1050), lines=[((345, 0, 150), (400, 0, 150))])
def step_station():
    o = col(workstation(1)); o = {k: v for k, v in o.items()}
    picture("step_8_station", o, ((-820, -1330, 1000), (0, 10, 230), 37), [("Station S1, arm_a", (-250, -60, 5), (.12, .66)), ("Part nest", (-100, -205, 8), (.24, .90)), ("Transfer pad", (30, -50, 8), (.62, .88)), ("Bin", (-100, 200, 38), (.55, .30)), ("Marker tile 2", (300, -250, 5), (.90, .78)), ("Overhead camera", (0, -16, 620), (.30, .06)), ("Side camera", (376, 205, 420), (.92, .24)), ("Station S2, free\nfor the second arm", (250, 0, 0), (.90, .52))], size=(1700, 1150), fs=22)
VIEWS = dict(overview_1=overview_1, overview_2=overview_2, handoff=handoff, coupon=step_coupon, base=step_base, turret=step_turret, upper=step_upper, fore=step_fore, wrist=step_wrist, tool=step_tool, station=step_station)
if __name__ == "__main__":
    for n in (sys.argv[1:] or VIEWS):
        # Shows: Shaded views of the proposed, unbuilt v1 arm and workstation, and exploded views of each assembly step.
        # Methods:
        # 1. The parts are the solids of the CAD source, placed by the same joint geometry as the load calculation.
        # 2. In the assembly steps, parts are moved apart along the direction they are fitted.
        # 3. Labels point to the centre of a part or to a named point on it.
        VIEWS[n](); print(n)

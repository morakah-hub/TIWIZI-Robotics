"""Dimensioned side view drawn from params.py. Writes side_view.svg."""
import sys, pathlib, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from kin import *
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle
INK, MUT, BLUE, ORG, ZONE = "#1d2733", "#5f6b78", "#2b6cb0", "#c2571a", "#dcebf7"
P_PICK, P_PLACE, P_LIFT = ik(R_TARGET, Z_GRASP), ik(180, Z_GRASP), ik(R_TARGET, Z_GRASP+Z_LIFT)

def bar(ax, a, b, w, fc, ec, z=4, alpha=1, ls="-"):
    a, b = np.array(a), np.array(b); u = (b-a)/np.linalg.norm(b-a); n = np.array([-u[1], u[0]])*w/2
    ax.add_patch(Polygon([a+n, b+n, b-n, a-n], closed=True, fc=fc, ec=ec, lw=1, zorder=z, alpha=alpha, ls=ls, joinstyle="round"))
def body(ax, a, b, s0, s1, w, fc, ec, z=5):
    a, b = np.array(a), np.array(b); u = (b-a)/np.linalg.norm(b-a); bar(ax, a+u*s0, a+u*s1, w, fc, ec, z)
def dim(ax, a, b, txt, off=(0, 0), rot=0, ha="center", va="center", fs=9.5, c=INK):
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>,head_width=.18,head_length=.4", lw=.9, color=c, shrinkA=0, shrinkB=0), zorder=8)
    m = ((a[0]+b[0])/2+off[0], (a[1]+b[1])/2+off[1])
    ax.text(*m, txt, rotation=rot, ha=ha, va=va, fontsize=fs, color=c, zorder=9, bbox=dict(fc="white", ec="none", pad=1.2, alpha=.92))
def ext(ax, xs, ys): ax.plot(xs, ys, color=MUT, lw=.6, zorder=2)

def arm(ax, q, ghost=False):
    S, E, W, T = points(q)
    if ghost:
        ax.plot([S[0], E[0], W[0], T[0]], [S[1], E[1], W[1], T[1]], color="#8a96a3", lw=2.2, ls=(0, (4, 2)), zorder=3)
        for p in (E, W): ax.add_patch(Circle(p, 5, fc="white", ec="#8a96a3", lw=1.2, zorder=3))
        return
    bar(ax, S, E, 34, "#c9d8e8", INK); bar(ax, E, W, 28, "#c9d8e8", INK)
    body(ax, S, E, 118, 163, 25, "#4a5563", INK); body(ax, E, W, 118, 163, 25, "#4a5563", INK)          # elbow, wrist servos
    body(ax, W, T, 0, 26, 30, "#c9d8e8", INK); body(ax, W, T, 26, 32, 50, ORG, INK, 6); body(ax, W, T, 32, 38, 50, "#f0a66b", INK, 6)
    body(ax, W, T, 38, 78, 36, "#4a5563", INK)                                                             # gripper servo
    for s in (-1, 1): ax.add_patch(Rectangle((T[0]+s*19-4, T[1]-14), 8, 68, fc="#e3e8ee", ec=INK, lw=1, zorder=6))
    for p in (S, E, W): ax.add_patch(Circle(p, 11, fc="white", ec=INK, lw=1.4, zorder=7)); ax.add_patch(Circle(p, 2.2, fc=INK, zorder=8))

def base(ax):
    bw = BASE_PLATE[0]/2
    ax.add_patch(Rectangle((-bw, 0), 2*bw, BASE_PLATE[2], fc="#9aa7b4", ec=INK, lw=1, zorder=4))
    ax.add_patch(Rectangle((-42, BASE_PLATE[2]), 84, 70-BASE_PLATE[2], fc="#e3e8ee", ec=INK, lw=1, zorder=4))      # yaw housing
    ax.add_patch(Rectangle((-18, 20), 36, 45, fc="#4a5563", ec=INK, lw=1, zorder=5))     # yaw servo
    ax.add_patch(Rectangle((-36, 70), 72, 8, fc="#f0a66b", ec=INK, lw=1, zorder=5))      # bearing
    ax.add_patch(Polygon([(-36, 78), (36, 78), (24, 168), (-24, 168)], fc="#c9d8e8", ec=INK, lw=1, zorder=3))
    ax.plot([0, 0], [-14, 205], color=MUT, lw=.8, ls=(0, (8, 2, 2, 2)), zorder=6)

def table(ax, x0=-150, x1=490):
    ax.add_patch(Rectangle((x0, -16), x1-x0, 16, fc="#efe9df", ec="none", zorder=1)); ax.plot([x0, x1], [0, 0], color=INK, lw=1.2, zorder=3)

def sweep(ax):
    r = np.linspace(40, 360, 321); z = np.linspace(0, 420, 421)
    M = np.array([[1.0 if (zz >= 10 and (q := ik(rr, zz)) and in_limits(q)) else 0.0 for rr in r] for zz in z])
    ax.contourf(r, z, M, levels=[.5, 1.5], colors=[ZONE], zorder=0); ax.contour(r, z, M, levels=[.5], colors=["#8db7dc"], linewidths=1, zorder=0)
    return M, r, z

def draw(ax, labels=True):
    table(ax); M, r, z = sweep(ax); base(ax); arm(ax, P_PLACE, True); arm(ax, P_LIFT, True); arm(ax, P_PICK)
    S, E, W, T = points(P_PICK)
    w, h = PART[0], PART[2]
    ax.add_patch(Rectangle((R_TARGET-w/2, 0), w, h, fc="#e9b949", ec=INK, lw=1, zorder=5))
    ax.add_patch(Rectangle((180-w/2, 0), w, h, fc="none", ec="#8a96a3", lw=1, ls="--", zorder=5))
    ax.plot(*T, marker="+", ms=11, mew=1.8, color="#b3202a", zorder=10)
    if not labels: return M, r, z
    dim(ax, (0, -34), (R_TARGET, -34), "300  reach to grasp centre"); ext(ax, [0, 0], [-40, -14]); ext(ax, [300, 300], [-40, 25])
    dim(ax, (-90, -56), (90, -56), "180 base"); ext(ax, [-90, -90], [-61, 0]); ext(ax, [90, 90], [-61, 0])
    dim(ax, (-112, 0), (-112, H_SHOULDER), "150", rot=90); ext(ax, [-117, 0], [150, 150])
    u = np.array([E[0]-S[0], E[1]-S[1]])/L1; n = np.array([-u[1], u[0]])*36; dim(ax, tuple(S+n), tuple(E+n), "165", rot=math.degrees(math.atan2(u[1], u[0])))
    for p in (S, E): ext(ax, [p[0], p[0]+n[0]*1.12], [p[1], p[1]+n[1]*1.12])
    u = np.array([W[0]-E[0], W[1]-E[1]])/L2; n = np.array([-u[1], u[0]])*36; dim(ax, tuple(E+n), tuple(W+n), "165", rot=math.degrees(math.atan2(u[1], u[0])))
    for p in (E, W): ext(ax, [p[0], p[0]+n[0]*1.12], [p[1], p[1]+n[1]*1.12])
    dim(ax, (352, T[1]), (352, W[1]), "130", rot=90, off=(0, 0)); ext(ax, [308, 357], [W[1], W[1]]); ext(ax, [306, 357], [T[1], T[1]])
    dim(ax, (384, T[1]), (384, T[1]+Z_LIFT), "100 lift", rot=90); ext(ax, [357, 389], [T[1], T[1]]); ext(ax, [306, 389], [T[1]+100]*2)
    kw = dict(fontsize=9.5, color=INK, zorder=9, ha="center", bbox=dict(fc="white", ec="none", pad=1, alpha=.85))
    def call(t, xy, xt, **k): ax.annotate(t, xy, xt, arrowprops=dict(arrowstyle="-", lw=.8, color=INK, shrinkB=0), **{**kw, **k})
    call("J1 yaw  ±150°\nSTS3215", (-18, 40), (-98, 238), ha="center"); call("J2 shoulder −5…115°\nSTS3250", (-9, 157), (-60, 290))
    call("J3 elbow −140…0°\nSTS3215", (E[0]+3, E[1]+10), (205, 330)); call("J4 wrist −110…60°\nSTS3215", (W[0]+10, W[1]+3), (432, 262))
    call("Tool interface", (T[0]+26, W[1]-30), (440, 172)); call("Gripper\nSTS3215", (T[0]+18, W[1]-48), (440, 118))
    call("Part 30×30×40 mm\n97 g aluminium", (315, 10), (440, 24))
    ax.text(236, 120, "Swept reach of\ngrasp centre,\ntool vertical", fontsize=9.5, color=BLUE, ha="center", va="center", zorder=9)
    ax.text(180, -8, "place, 180", fontsize=8.5, color=MUT, ha="center", va="center", zorder=9)
    return M, r, z
def finish(ax):
    ax.set_aspect("equal"); ax.set_xlim(-155, 492); ax.set_ylim(-68, 352); ax.axis("off")
if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig = plt.figure(figsize=(10.4, 7.4)); ax = fig.add_axes([.01, .01, .98, .89]); M, r, z = draw(ax); finish(ax)
    fig.text(.02, .965, "TIWIZI-Hardware-v0 side view: 4-axis tabletop arm, pick at 300 mm", fontsize=14, weight="bold", color=INK)
    fig.text(.02, .925, "Proposed hardware • unbuilt.  All dimensions mm, drawn to scale.  Dashed: 100 mm lift and place at 180 mm.", fontsize=10, color=MUT)
    row = M[int(np.argmin(abs(z-Z_GRASP)))]; print("tool-down reach at z=25: %.0f to %.0f mm" % (r[row > 0].min(), r[row > 0].max()))
    # Shows: Side view of the proposed 4-axis arm: scale drawing, x reach and z height in mm; pick pose solid, lift and place poses dashed, reach shaded.
    # Methods:
    # 1. Joint angles come from inverse kinematics for the grasp centre at 300 mm and 180 mm with the tool vertical.
    # 2. The shaded area is every grasp-centre position with the tool vertical that satisfies the joint limits, on a 1 mm grid.
    # 3. All link lengths and joint limits come from one parameter file; masses and part shapes are design estimates.
    fig.savefig(ROOT/"drawings/side_view.svg"); fig.savefig("/tmp/side.png", dpi=90); plt.close(fig)
    # same drawing without its title, for the share screen
    fig = plt.figure(figsize=(10.4, 6.75)); ax = fig.add_axes([0, 0, 1, 1]); draw(ax); finish(ax); fig.savefig(ROOT/"drawings/side_view_plain.svg"); plt.close(fig)

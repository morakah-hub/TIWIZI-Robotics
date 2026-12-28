"""Dimensioned drawings from params.py and frames.json: top view of the station and side view of the arm. Writes drawings/*.svg"""
import sys, pathlib, json, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from kin import *
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon, Wedge, FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"}); INK, MUT, BLUE, ORG = "#1d2733", "#5f6b78", "#2b6cb0", "#b04510"
FR = json.load(open(ROOT/"station/frames.json")); J = json.load(open(ROOT/"calc/loads.json")); RMIN, RMAX = J["reach_ok_mm"][0], int(R_MAX); HW = json.load(open(ROOT/"checks/results.json"))["interlock_half_width_mm"]
def dim(ax, a, b, t, rot=0, off=(0, 0), fs=9.5):
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<|-|>,head_width=.18,head_length=.4", lw=.9, color=INK, shrinkA=0, shrinkB=0), zorder=8); ax.text((a[0]+b[0])/2+off[0], (a[1]+b[1])/2+off[1], t, rotation=rot, ha="center", va="center", fontsize=fs, color=INK, zorder=9, bbox=dict(fc="white", ec="none", pad=1.2))
def ext(ax, *p): ax.plot(*zip(*p), color=MUT, lw=.6, zorder=2)
def rect(ax, xy, w, h, **k): ax.add_patch(Rectangle((xy[0]-w/2, xy[1]-h/2), w, h, **k))
def top(ax):
    rect(ax, (0, 0), BOARD[0], BOARD[1], fc="#f4eddf", ec=INK, lw=1.4, zorder=0)
    g = np.array([(x, y) for x in range(-400, 401, 50) for y in range(-250, 251, 50)]); ax.scatter(g[:, 0], g[:, 1], s=7, fc="white", ec="#9a917f", lw=.7, zorder=1)
    x, y = np.meshgrid(np.arange(-450, 451, 2), np.arange(-300, 301, 2)); m = [(np.hypot(x-s["xy"][0], y-s["xy"][1]) >= RMIN) & (np.hypot(x-s["xy"][0], y-s["xy"][1]) <= RMAX) for s in (FR["stations"]["S1"], FR["stations"]["S2"])]
    for k, c in zip(m, ("#bcd7ee", "#f3cfae")): ax.contourf(x, y, k.astype(float), levels=[.5, 1.5], colors=[c], alpha=.55, zorder=.5); ax.contour(x, y, k.astype(float), levels=[.5], colors=[c], linewidths=1.3, zorder=.6)
    ax.contourf(x, y, (m[0] & m[1]).astype(float), levels=[.5, 1.5], colors=["#4c9a6a"], alpha=.75, zorder=.7)
    ax.add_patch(Rectangle((-HW, -300), 2*HW, 600, fc="none", ec=ORG, lw=1.3, ls=(0, (6, 3)), zorder=3))
    for s, c in (("S1", BLUE), ("S2", ORG)):
        st = FR["stations"][s]; X, Y = st["xy"]; opt = s == "S2"; rect(ax, (X, Y), 130, 130, fc="#dfe7ef" if not opt else "#f6ebe1", ec=INK, lw=1.2, ls="-" if not opt else "--", zorder=4); ax.add_patch(Circle((X, Y), 36, fc="white", ec=INK, lw=1, zorder=5))
        d = 1 if st["yaw"] == 0 else -1; ax.annotate("", (X+d*58, Y), (X, Y), arrowprops=dict(arrowstyle="-|>", lw=1.6, color=c), zorder=6); ax.text(X, Y-50, f"{s}  {st['arm_id']}" + ("  (later)" if opt else ""), ha="center", va="center", fontsize=9, color=INK, zorder=6)
        for a in ((50, 50), (50, -50), (-50, 50), (-50, -50)): ax.add_patch(Circle((X+a[0], Y+a[1]), 3.5, fc=INK, zorder=6))
    lab = dict(nest="Part nest\n4 pockets", bin="Bin", handoff="Transfer pad", insertion="Insertion\ntest", bin_b="Bin")
    for n, mo in FR["modules"].items(): later = "status" in mo; rect(ax, mo["xy"], 120, 120, fc="#cfe0d5" if not later else "none", ec="#3f6b52", lw=1.1, ls="-" if not later else "--", zorder=2, alpha=.9); ax.text(mo["xy"][0], mo["xy"][1]+(0 if n != "handoff" else -22), lab[n], ha="center", va="center", fontsize=8.5, color="#24402f", zorder=7)
    for i, p in FR["tags"]["board"].items(): rect(ax, p, 120, 74, fc="white", ec=MUT, lw=.8, zorder=2.5); rect(ax, p, 60, 60, fc="#1c1c1c", ec="none", zorder=2.6); ax.text(p[0], p[1], i, color="white", fontsize=11, weight="bold", ha="center", va="center", zorder=2.7)
    for X in (-400, 400): rect(ax, (X, 209), 64, 146, fc="#e6ebf0", ec=INK, lw=.8, zorder=2); rect(ax, (X, 250), 20, 20, fc="#8a96a3", ec=INK, lw=.8, zorder=3)
    hx, hy, hz = FR["handoff_point"]["xyz"]; ax.plot(hx, hy, marker="*", ms=15, mfc="#e9b949", mec=INK, zorder=8); ax.annotate(f"Air hand-off\n(0, {hy}, {hz})", (hx+4, hy+6), (hx, hy+62), fontsize=8.5, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.7), zorder=9, bbox=dict(fc="white", ec="none", pad=1, alpha=.9))
    ax.annotate("", (60, 0), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=INK), zorder=9); ax.annotate("", (0, 60), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.4, color=INK), zorder=9); ax.text(66, 0, "x", fontsize=10, va="center", zorder=9); ax.text(-8, 58, "y", fontsize=10, ha="center", zorder=9); ax.add_patch(Circle((0, 0), 4, fc=INK, zorder=9))
    dim(ax, (-450, -330), (450, -330), "900"); dim(ax, (-480, -300), (-480, 300), "600", 90); dim(ax, (-250, -362), (250, -362), "500  arm spacing (450 or 550 by moving S2 one hole)")
    for X in (-250, 250): ext(ax, (X, -368), (X, -65))
    ext(ax, (-450, -336), (-450, -300)); ext(ax, (450, -336), (450, -300)); ext(ax, (-486, -300), (-450, -300)); ext(ax, (-486, 300), (-450, 300)); dim(ax, (350, -100), (400, -100), "50", off=(0, 13)); ext(ax, (350, -94), (350, -106)); ext(ax, (400, -94), (400, -106))
    dim(ax, (-HW, 318), (HW, 318), f"{2*HW}  one arm at a time"); ext(ax, (-HW, 324), (-HW, 300)); ext(ax, (HW, 324), (HW, 300)); ax.set_aspect("equal"); ax.set_xlim(-500, 470); ax.set_ylim(-378, 334); ax.axis("off")
def side(ax):
    def bar(a, b, w, fc, z=4, ls="-"): a, b = np.array(a, float), np.array(b, float); u = (b-a)/np.linalg.norm(b-a); n = np.array([-u[1], u[0]])*w/2; ax.add_patch(Polygon([a+n, b+n, b-n, a-n], closed=True, fc=fc, ec=INK, lw=1, zorder=z, ls=ls))
    def seg(a, b, s0, s1, w, fc, z=5): a, b = np.array(a, float), np.array(b, float); u = (b-a)/np.linalg.norm(b-a); bar(a+u*s0, a+u*s1, w, fc, z)
    q = ik(R_WORK, Z_GRASP); S, E, W, T = points(q); ax.add_patch(Rectangle((-120, -18), 470, 18, fc="#f4eddf", ec="none")); ax.plot([-120, 350], [0, 0], color=INK, lw=1.2)
    r, z = np.arange(100, 340, 1), np.arange(20, 330, 1); M = np.array([[1.0 if (k := ik(a, b)) and in_limits(k) and a <= RMAX else 0.0 for a in r] for b in z]); ax.contourf(r, z, M, levels=[.5, 1.5], colors=["#dcebf7"], zorder=0); ax.contour(r, z, M, levels=[.5], colors=["#8db7dc"], linewidths=1, zorder=0)
    ax.add_patch(Rectangle((-65, 0), 130, 9, fc="#c9d8e8", ec=INK, lw=1, zorder=4)); ax.add_patch(Rectangle((-42, 9), 84, 55, fc="#c9d8e8", ec=INK, lw=1, zorder=4)); ax.add_patch(Rectangle((-36, 64.5), 83, 7.5, fc="#c9d8e8", ec=INK, lw=1, zorder=4)); ax.add_patch(Rectangle((13.5, 72), 33, 59, fc="#c9d8e8", ec=INK, lw=1, zorder=4)); ax.add_patch(Rectangle((8.5, 72), 8.5, 99, fc="#aebfd0", ec=INK, lw=1, zorder=4)); ax.add_patch(Rectangle((17.6, 131), 24.8, 29, fc="#4a5563", ec=INK, lw=1, zorder=4))
    bar(S, E, 34, "#c9d8e8"); bar(E, W, 28, "#c9d8e8"); seg(S, E, L1-35, L1+10, 25, "#4a5563"); seg(E, W, L2-35, L2+10, 25, "#4a5563")
    seg(W, T, 0, 25, 22, "#c9d8e8"); ax.add_patch(Rectangle((T[0]-10, W[1]-57), 45, 32, fc="#4a5563", ec=INK, lw=1, zorder=5)); seg(W, T, X_FA, X_FA+6, 46, "#d9772f", 6); seg(W, T, X_FB, X_FB+6, 46, "#f0a66b", 6); ax.add_patch(Rectangle((T[0]-15, W[1]-97), 45, 25, fc="#4a5563", ec=INK, lw=1, zorder=5))
    ax.add_patch(Rectangle((T[0]-24, W[1]-JAW_TIP), 9, 78, fc="#f0a66b", ec=INK, lw=1, zorder=6)); ax.add_patch(Rectangle((T[0]+15, W[1]-JAW_TIP), 9, 58, fc="#f0a66b", ec=INK, lw=1, zorder=6)); ax.add_patch(Rectangle((T[0]-15, 0), 30, 40, fc="#e9b949", ec=INK, lw=1, zorder=5))
    a = math.radians(q[0]); P = np.array(S)+np.array([SPRING["arm"][0]*math.cos(a)-SPRING["arm"][1]*math.sin(a), SPRING["arm"][0]*math.sin(a)+SPRING["arm"][1]*math.cos(a)]); Q = np.array(S)+np.array(SPRING["mast"]); ax.plot([Q[0], P[0]], [Q[1], P[1]], color="#7b2d8b", lw=3.5, zorder=7, solid_capstyle="round")
    for p in (S, E, W): ax.add_patch(Circle(p, 10, fc="white", ec=INK, lw=1.3, zorder=8)); ax.add_patch(Circle(p, 2, fc=INK, zorder=9))
    ax.plot([0, 0], [-14, 190], color=MUT, lw=.8, ls=(0, (8, 2, 2, 2)), zorder=6); ax.plot(*T, marker="+", ms=11, mew=1.8, color="#b3202a", zorder=10)
    dim(ax, (0, -36), (R_WORK, -36), f"{R_WORK:.0f}  working radius (limit {RMAX})"); ext(ax, (0, -42), (0, -14)); ext(ax, (R_WORK, -42), (R_WORK, 0)); dim(ax, (-65, -58), (65, -58), "130 base"); ext(ax, (-65, -64), (-65, 0)); ext(ax, (65, -64), (65, 0)); dim(ax, (-88, 0), (-88, H_SHOULDER), f"{H_SHOULDER:.0f}", 90); ext(ax, (-94, H_SHOULDER), (S[0], H_SHOULDER)); dim(ax, (0, 200), (X_SHOULDER, 200), "30", off=(0, 11)); ext(ax, (0, 188), (0, 206)); ext(ax, (30, 160), (30, 206))
    for A, B in ((S, E), (E, W)): u = np.array([B[0]-A[0], B[1]-A[1]])/150; n = np.array([-u[1], u[0]])*34; dim(ax, tuple(np.array(A)+n), tuple(np.array(B)+n), "150", math.degrees(math.atan2(u[1], u[0]))); ext(ax, A, tuple(np.array(A)+n*1.12)); ext(ax, B, tuple(np.array(B)+n*1.12))
    dim(ax, (318, T[1]), (318, W[1]), f"{L_TOOL:.0f}", 90); ext(ax, (W[0]+10, W[1]), (324, W[1])); ext(ax, (T[0]+26, T[1]), (324, T[1]))
    def call(t, xy, xt, c=INK): ax.annotate(t, xy, xt, fontsize=9.3, color=c, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=.8, color=c, shrinkB=0), zorder=11, bbox=dict(fc="white", ec="none", pad=1, alpha=.88))
    call("Gravity spring", tuple((P+Q)/2), (-58, 262), "#7b2d8b"); call("J2 shoulder 8…100°", (S[0]-6, S[1]+8), (-62, 222)); call("J3 elbow −140…0°", (E[0], E[1]+10), (150, 318)); call("J4 wrist −105…72°", (W[0]+9, W[1]+5), (318, 232)); call("J5 roll ±150°", (T[0]+35, W[1]-42), (356, 142)); call("Tool interface", (T[0]+23, X_FA and W[1]-X_FB), (358, 112)); call("Gripper, one\nmoving jaw", (T[0]+24, W[1]-110), (362, 72)); call("J1 yaw ±150°", (-42, 40), (-108, 98))
    ax.set_aspect("equal"); ax.set_xlim(-140, 396); ax.set_ylim(-68, 330); ax.axis("off")
if __name__ == "__main__":
    for f, fn, sz, t, sub in (("station_top_view", top, (12.2, 9.7), "TIWIZI v1 workstation, top view", f"Proposed hardware • unbuilt.  mm.  Blue and orange: table area each arm can work in with 100 g ({RMIN} to {RMAX} mm).  Green: shared.  Dashed parts come with the second arm."),
                             ("arm_side_view", side, (10.6, 8.6), "TIWIZI v1 arm, side view at the 250 mm pick", "Proposed hardware • unbuilt.  mm, to scale.  Shaded: grasp-centre reach with the tool vertical.")):
        for tag in ("", "_plain")[:1 if f == "station_top_view" else 2]:
            k = 1 if not tag else .72; h = sz[1] if not tag else sz[1]*.905*k; fig = plt.figure(figsize=(sz[0]*k, h)); ax = fig.add_axes([.005, .005, .99, .90 if not tag else .99]); fn(ax)
            if not tag: fig.text(.02, .965, t, fontsize=14, weight="bold", color=INK); fig.text(.02, .932, sub, fontsize=9.6, color=MUT)
            # Shows: Dimensioned scale drawing of the proposed v1 workstation or arm, in mm.
            # Methods:
            # 1. All sizes come from the design parameter file and the station frame file.
            # 2. The reach areas are the radii where every joint stays under 80 percent of its catalogue rating with a 100 g object.
            # 3. The dashed centre band is the zone that only one arm may enter, from the tool's widest radius plus 10 mm.
            fig.savefig(ROOT/f"drawings/{f}{tag}.svg"); (fig.savefig(ROOT/f"drawings/{f}.png", dpi=120) if f == "station_top_view" else None); plt.close(fig)

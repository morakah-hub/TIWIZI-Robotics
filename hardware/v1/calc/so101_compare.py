"""SO-101 gravity loads from its own published MuJoCo model, by the same rules as v1.  python calc/so101_compare.py <path to SO-ARM100>"""
import sys, json, pathlib, math, numpy as np, mujoco, scipy.optimize as so
ROOT = pathlib.Path(__file__).resolve().parents[1]; REPO = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "SO-ARM100"); m = mujoco.MjModel.from_xml_path(str(REPO/"Simulation/SO101/so101_new_calib.xml")); d = mujoco.MjData(m)
s = m.site("gripperframe").id; mujoco.mj_forward(m, d); ax = d.xanchor[0].copy(); J = np.zeros((3, m.nv)); out = {"moving_mass_g": round(1e3*m.body_mass[2:].sum())}
def fk(q): d.qpos[:] = 0; d.qvel[:] = 0; d.qpos[1:4] = q; mujoco.mj_forward(m, d); return d.site_xpos[s].copy()
def cost(q, r, z): p = fk(q); w = d.xanchor[3]; t = (p-w)/np.linalg.norm(p-w); return [(np.hypot(*(p-ax)[:2])-r)*1e3, (p[2]-z)*1e3, (t[2]+1)*60]
for r in (.20, .25, .27):
    best = None
    for x in np.random.default_rng(0).uniform(-1.5, 1.5, (60, 3)):
        o = so.least_squares(cost, x, args=(r, .025), bounds=([-1.74, -1.69, -1.65], [1.74, 1.69, 1.65])); p = fk(o.x)
        if o.cost < 2 and p[0] > ax[0] and (best is None or o.cost < best.cost): best = o
    p = fk(best.x); g = d.qfrc_bias.copy(); mujoco.mj_jacSite(m, d, J, None, s); F = np.array([0, 0, -.981]); T = g-J.T@F;
    row = dict(shoulder_hold_Nm=round(abs(float(T[1])), 2), elbow_hold_Nm=round(abs(float(T[2])), 2)); row["hold_pct_12V_0.98Nm"] = round(100*row["shoulder_hold_Nm"]/.981); row["hold_pct_7.4V_0.49Nm"] = round(100*row["shoulder_hold_Nm"]/.490); out[f"r{int(r*1000)}"] = row
json.dump(out, open(ROOT/"calc/so101_compare.json", "w"), indent=1); print(json.dumps(out, indent=0))

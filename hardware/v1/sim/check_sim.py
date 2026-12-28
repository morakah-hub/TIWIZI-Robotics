"""Simulation checks: gravity torque against kin.py, sag with and without the spring, a scripted pick, and tag detection through the overhead camera. Writes checks/sim.json"""
import os, sys, pathlib, json, math; os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]+[str(ROOT/d) for d in ("arm", "station", "sim")]
import numpy as np, mujoco, cv2; from build_mjcf import *
R = {}; J = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
def load_m(f): m = mujoco.MjModel.from_xml_path(str(f)); return m, mujoco.MjData(m)
def setq(m, d, a, q):
    for n, v in zip(J, q): d.joint(f"{a}_{n}").qpos[0] = math.radians(v)
nos = scene(1, spring=False, name="_nospring"); m, d = load_m(ROOT/"sim/station_1arm.xml"); mn, dn = load_m(nos)
emp = [x for x in masses() if x[0] != "Object"]
for r in (200, 250, 270):
    q = (0, *ik(r, 25), 0, 0); mujoco.mj_resetData(mn, dn); setq(mn, dn, "arm_a", q); mujoco.mj_forward(mn, dn); mujoco.mj_resetData(m, d); setq(m, d, "arm_a", q); mujoco.mj_forward(m, d)
    g = lambda D, n: float(D.joint(f"arm_a_{n}").qfrc_bias[0]-D.joint(f"arm_a_{n}").qfrc_passive[0])
    R[f"gravity_empty_{r}"] = dict(shoulder_mujoco=round(g(dn, "shoulder_lift"), 3), shoulder_kin=round(load(q[1:4], "q2", emp)["static"], 3), elbow_mujoco=round(g(dn, "elbow_flex"), 3), elbow_kin=round(load(q[1:4], "q3", emp)["static"], 3), shoulder_with_spring_mujoco=round(g(d, "shoulder_lift"), 3), shoulder_with_spring_kin=round(load(q[1:4], "q2", emp)["static"]-spring_torque(q[1])[0], 3))
# sag of the grasp centre when the servos are commanded to the exact angles, 0 and 100 g
for kp, lab, (M, D) in ((k, l, x) for k in (KP, 998.22) for l, x in (("spring", (m, d)), ("no_spring", (mn, dn)))):   # both servo stiffnesses published for the SO-101
    M.actuator_gainprm[:, 0] = kp; M.actuator_biasprm[:, 1] = -kp
    for g_obj in (0, 0.1):
        mujoco.mj_resetData(M, D); q = (0, *ik(250, 60), 0, 0); setq(M, D, "arm_a", q); D.ctrl[:6] = [math.radians(v) for v in q]; mujoco.mj_forward(M, D); s = D.site("arm_a_grasp").id; p0 = D.site_xpos[s].copy(); b = M.body("arm_a_gripper").id
        for _ in range(3000): D.xfrc_applied[b] = 0; F = np.array([0, 0, -9.81*g_obj]); D.xfrc_applied[b, :3] = F; D.xfrc_applied[b, 3:] = np.cross(D.site_xpos[s]-D.xipos[b], F); mujoco.mj_step(M, D)
        R[f"sag_mm_kp{kp:.0f}_{lab}_{int(g_obj*1000)}g"] = [round(float(v)*1e3, 1) for v in D.site_xpos[s]-p0]
m.actuator_gainprm[:, 0] = KP; m.actuator_biasprm[:, 1] = -KP
# scripted pick of block_1 from the nest: feed-forward on the setpoint cancels the static sag (offset = holding torque / kp)
mujoco.mj_resetData(m, d); d.ctrl[:] = 0; aid = "arm_a"; blk = m.body("block_1").id; bx, by = -100+25, -150-25
def tgt(z, op, dx=-1.5): p = aim("S1", (bx+dx, by), z, roll="square"); return np.array([*p["q"], opening_to_phi(op)]), p["ok"]
start, ok = tgt(140, 38); setq(m, d, aid, start); d.ctrl[:6] = np.radians(start); mujoco.mj_forward(m, d); frames = []; cur = start.copy(); log = []
jid = [m.joint(f"{aid}_{n}").dofadr[0] for n in J]
def go(goal, T):
    global cur
    n = int(T/m.opt.timestep); a = cur.copy()
    for i in range(n):
        s = i/n; s = s*s*(3-2*s); ref = np.radians(a+(goal-a)*s); ff = (d.qfrc_bias[jid]-d.qfrc_passive[jid]*0)/KP; ff[5] = 0; sp = d.qfrc_passive[jid]; spr = np.zeros(6); spr[1] = spring_torque(math.degrees(d.qpos[m.joint(f"{aid}_shoulder_lift").qposadr[0]]))[0]/KP
        d.ctrl[:6] = ref+ff-spr*np.array([0, 1, 0, 0, 0, 0]); mujoco.mj_step(m, d)
    cur = goal.copy()
z0 = d.xpos[blk].copy()
for z in range(130, 28, -10): go(tgt(z, 38)[0], .2)                      # straight line: 10 mm waypoints
go(tgt(29, 38)[0], .3); go(tgt(29, 38)[0], .3); mid = d.site_xpos[m.site("arm_a_grasp").id].copy(); go(tgt(29, 29, 0)[0], .8); go(tgt(29, 29, 0)[0], .4)
for z in range(39, 130, 10): go(tgt(z, 29, 0)[0], .2)
go(tgt(129, 29, 0)[0], 1.5); up = d.xpos[blk].copy()
R["pick_sim"] = dict(limits_ok=ok, grasp_error_mm=[round(float(v), 1) for v in (mid*1e3-np.array([bx-1.5, by, 29]))], lift_mm=round(float(up[2]-z0[2])*1e3, 1), jaw_torque_Nm=round(float(abs(d.actuator("arm_a_gripper").force[0])), 2), shoulder_torque_Nm=round(float(d.actuator("arm_a_shoulder_lift").force[0]), 2), elbow_torque_Nm=round(float(d.actuator("arm_a_elbow_flex").force[0]), 2))
try:
    rend = mujoco.Renderer(m, 1080, 1920); rend.update_scene(d, "overhead"); img = rend.render(); cv2.imwrite(str(ROOT/"drawings/sim_overhead.png"), img[:, :, ::-1]); rend.update_scene(d, "side"); cv2.imwrite(str(ROOT/"drawings/sim_side.png"), rend.render()[:, :, ::-1]); rend.update_scene(d, "arm_a_wrist_cam"); cv2.imwrite(str(ROOT/"drawings/sim_wrist.png"), rend.render()[:, :, ::-1])
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), cv2.aruco.DetectorParameters()); f = 540/math.tan(math.radians(26.1)); K = np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]])
    for cam in ("overhead", "side"):
        rend.update_scene(d, cam); c, ids, _ = det.detectMarkers(cv2.cvtColor(rend.render(), cv2.COLOR_RGB2GRAY)); ids = [] if ids is None else [int(i) for i in ids.flatten()]; obj, pic = [], []
        for i, q in zip(ids, c):
            x, y = FR["tags"]["board"][str(i)]; obj += [(x-30, y+30, 5), (x+30, y+30, 5), (x+30, y-30, 5), (x-30, y-30, 5)]; pic += list(q[0])
        out = dict(ids=sorted(ids))
        if len(ids) >= 2:
            _, rv, tv = cv2.solvePnP(np.array(obj, float), np.array(pic, float), K, None); Rm, _ = cv2.Rodrigues(rv); C0 = (-Rm.T@tv).ravel(); pr, _ = cv2.projectPoints(np.array(obj, float), rv, tv, K, None)
            out.update(camera_mm=[round(float(v), 1) for v in C0], true_mm=st.FR["cameras"][cam]["xyz"], reproj_px=round(float(np.sqrt(np.mean(np.sum((pr[:, 0]-np.array(pic))**2, 1)))), 2))
        R["tags_"+cam] = out
except Exception as e: R["render"] = "not run: "+repr(e)[:200]
nos.unlink(); json.dump(R, open(ROOT/"checks/sim.json", "w"), indent=1); print(json.dumps(R, indent=1))

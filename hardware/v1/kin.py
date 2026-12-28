"""Planar kinematics, gravity, acceleration and spring torques."""
import math, json, pathlib
from params import *
ROOT = pathlib.Path(__file__).resolve().parent

def ik(r, z, phi=-90.0, lt=L_TOOL):
    p = math.radians(phi); wx, wz = r-X_SHOULDER-lt*math.cos(p), z-lt*math.sin(p)-H_SHOULDER; d = math.hypot(wx, wz)
    if d > L1+L2 or d < 1e-6: return None
    a = math.acos(d/(2*L1)); b = math.acos(max(-1, min(1, (L1**2+L2**2-d**2)/(2*L1*L2))))
    q2 = math.degrees(math.atan2(wz, wx)+a); q3 = math.degrees(b)-180
    return q2, q3, phi-q2-q3
def in_limits(q): return all(LIMITS[k][0]-1e-6 <= v <= LIMITS[k][1]+1e-6 for k, v in zip(("q2", "q3", "q4"), q))
def points(q):
    a1, a2, a3 = (math.radians(x) for x in (q[0], q[0]+q[1], q[0]+q[1]+q[2])); S = (X_SHOULDER, H_SHOULDER)
    E = (S[0]+L1*math.cos(a1), S[1]+L1*math.sin(a1)); W = (E[0]+L2*math.cos(a2), E[1]+L2*math.sin(a2))
    return S, E, W, (W[0]+L_TOOL*math.cos(a3), W[1]+L_TOOL*math.sin(a3))

def masses():
    """(name, g, +/- g, member, distance along member). Printed parts from arm/masses.json (CAD volume, centroid)."""
    f = ROOT/"arm/masses.json"; cad = json.load(open(f)) if f.exists() else dict(upper=[75, 75], fore=[55, 75], yoke=[30, 25], flange_a=[10, 58], gripper=[42, 90], jaw=[16, 100])
    sv = lambda j: SERVO_G[JOINT_SERVO[j]]; m = []
    pr = lambda n, mem: (n, cad[n][0], cad[n][0]*UNC, mem, cad[n][1])
    m += [pr("upper", "upper"), ("elbow servo", sv("q3"), 2, "upper", L1-14), ("elbow screws", SCREWS_G, 2, "upper", L1), ("cables", CABLE_G, CABLE_G*.4, "upper", L1)]
    m += [pr("fore", "fore"), ("wrist servo", sv("q4"), 2, "fore", L2-14), ("wrist screws", SCREWS_G, 2, "fore", L2)]
    m += [pr("yoke", "tool"), ("roll servo", sv("q5"), 2, "tool", 37), pr("flange_a", "tool"), pr("gripper", "tool"), ("gripper servo", sv("grip"), 2, "tool", 83), pr("jaw", "tool"),
          ("tool screws", SCREWS_G*1.5, 3, "tool", 62), ("wrist camera", CAM_G, CAM_G*.3, "tool", 70), ("Object", OBJECT_G, OBJECT_G*.05, "tool", L_TOOL)]
    return m
def place(q, ms):
    S, E, W, T = points(q); o = {"upper": (S, q[0]), "fore": (E, q[0]+q[1]), "tool": (W, sum(q[:3]))}; out = []
    for n, m, d, mem, s in ms:
        (x, z), a = o[mem]; a = math.radians(a); out.append((n, m/1e3, d/1e3, mem, x+s*math.cos(a), z+s*math.sin(a)))
    return out
def load(q, j, ms, alpha=ALPHA):
    S, E, W, _ = points(q); ax = {"q2": S, "q3": E, "q4": W}[j]; mem = {"q2": ("upper", "fore", "tool"), "q3": ("fore", "tool"), "q4": ("tool",)}[j]
    p = [x for x in place(q, ms) if x[3] in mem]; g = lambda i: sum(x[i]*G*(x[4]-ax[0])/1e3 for x in p)
    return dict(static=g(1), inertial=alpha*sum(x[1]*((x[4]-ax[0])**2+(x[5]-ax[1])**2)/1e6 for x in p), unc=sum(abs(x[2]*G*(x[4]-ax[0])/1e3) for x in p))
def spring_torque(q2, sp=None):
    """Assist torque (N·m, positive lifts the arm) of the extension spring between a fixed mast pin and a pin on the upper arm."""
    sp = sp or SPRING; a = math.radians(q2); mx, mz = sp["mast"]; s, h = sp["arm"]
    px, pz = s*math.cos(a)-h*math.sin(a), s*math.sin(a)+h*math.cos(a); dx, dz = mx-px, mz-pz; L = math.hypot(dx, dz)
    F = sp["n"]*(sp["F0"]+sp["rate"]*(L-sp["L0"])) if L > sp["L0"] else 0.0
    return F*(px*dz-pz*dx)/L/1e3, F, L

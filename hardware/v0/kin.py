"""Planar kinematics and gravity/inertia sums. Pure Python + math."""
import math
from params import *

def ik(r, z, phi=-90.0):
    """Elbow-up IK for grasp centre (r, z) at tool angle phi. Returns q2, q3, q4 (deg) or None."""
    p = math.radians(phi)
    wx, wz = r - L_TOOL*math.cos(p), z - L_TOOL*math.sin(p) - H_SHOULDER
    d = math.hypot(wx, wz)
    if d > L1 + L2 or d < abs(L1 - L2) + 1e-9: return None
    a = math.acos((L1**2 + d**2 - L2**2) / (2*L1*d))
    b = math.acos((L1**2 + L2**2 - d**2) / (2*L1*L2))
    q2 = math.degrees(math.atan2(wz, wx) + a); q3 = math.degrees(b) - 180.0
    return q2, q3, phi - q2 - q3

def in_limits(q):
    return all(LIMITS[k][0] - 1e-6 <= v <= LIMITS[k][1] + 1e-6 for k, v in zip(("q2", "q3", "q4"), q))

def points(q):
    """Shoulder, elbow, wrist, grasp centre in (x, z)."""
    a1, a2, a3 = (math.radians(x) for x in (q[0], q[0]+q[1], sum(q)))
    S = (0.0, H_SHOULDER); E = (S[0]+L1*math.cos(a1), S[1]+L1*math.sin(a1))
    W = (E[0]+L2*math.cos(a2), E[1]+L2*math.sin(a2)); T = (W[0]+L_TOOL*math.cos(a3), W[1]+L_TOOL*math.sin(a3))
    return S, E, W, T

def mass_points(q, masses):
    S, E, W, T = points(q); o = {"upper": (S, q[0]), "fore": (E, q[0]+q[1]), "tool": (W, sum(q))}
    out = []
    for n, m, dm, mem, s, _ in masses:
        (x, z), a = o[mem]; a = math.radians(a)
        out.append((n, m/1000, dm/1000, mem, x + s*math.cos(a), z + s*math.sin(a)))
    return out

def joint_load(q, joint, masses, alpha=ALPHA):
    """Static gravity torque, inertial torque at alpha (all distal mass as one rigid body), mass uncertainty."""
    S, E, W, T = points(q); ax = {"q2": S, "q3": E, "q4": W}[joint]
    dist = {"q2": ("upper", "fore", "tool"), "q3": ("fore", "tool"), "q4": ("tool",)}[joint]
    mp = [p for p in mass_points(q, masses) if p[3] in dist]
    arm = [(p[4]-ax[0])/1000 for p in mp]
    static = sum(p[1]*G*r for p, r in zip(mp, arm))
    inert = alpha*sum(p[1]*(((p[4]-ax[0])**2+(p[5]-ax[1])**2)/1e6) for p in mp)
    worst = sum(abs(p[2]*G*r) for p, r in zip(mp, arm)); rss = math.sqrt(sum((p[2]*G*r)**2 for p, r in zip(mp, arm)))
    return dict(static=static, inertial=inert, unc_worst=worst, unc_rss=rss,
                design=static+inert+worst, contrib=[(p[0], p[1]*G*r) for p, r in zip(mp, arm)])

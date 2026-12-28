"""Backlash and sag at the working radius, build-tolerance Monte Carlo, grip force. Writes calc/positioning.json"""
import sys, json, pathlib, math, random
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from kin import *
R = {}; th = math.radians(BACKLASH_DEG); c2 = 2*math.radians(COUNT_DEG)
for r in (200, 250, 270):
    q = ik(r, Z_GRASP); S, E, W, P = points(q); vec = lambda a, d: (-(P[1]-a[1])*d, (P[0]-a[0])*d)
    def span(parts):
        pts = [(0, 0)]
        for a, d in parts: v = vec(a, d); pts = [p for x, y in pts for p in ((x, y), (x+v[0], y+v[1]))]
        return max(math.dist(a, b) for a in pts for b in pts)
    R[f"r{r}"] = dict(yaw=round(r*th, 2), shoulder=round(math.dist(S, P)*th, 2), elbow=round(math.dist(E, P)*th, 2), wrist=round(L_TOOL*th, 2), all_float_mm=round(math.hypot(span([(S, th), (E, th), (W, th)]), r*th), 1),
        seated_mm=round(math.hypot(span([(W, th+c2), (S, c2), (E, c2)]), r*(th+c2)), 1))
random.seed(1); err = []; q = ik(250, 25)
for _ in range(20000):                                                   # uncalibrated build: lengths +/-0.4 mm, joint zeros +/-1 deg, station +/-0.3 mm and +/-0.15 deg (uniform)
    u = random.uniform; a1 = math.radians(q[0]+u(-1, 1)); a2 = a1+math.radians(q[1]+u(-1, 1)); a3 = a2+math.radians(q[2]+u(-1, 1)); y = math.radians(u(-1, 1)+u(-.15, .15))
    x = X_SHOULDER+u(-.4, .4)+(L1+u(-.4, .4))*math.cos(a1)+(L2+u(-.4, .4))*math.cos(a2)+(L_TOOL+u(-.4, .4))*math.cos(a3); z = H_SHOULDER+u(-.4, .4)+(L1)*math.sin(a1)+L2*math.sin(a2)+L_TOOL*math.sin(a3)
    err.append(math.dist((x*math.cos(y)+u(-.3, .3), x*math.sin(y)+u(-.3, .3), z), (250, 0, 25)))
err.sort(); R["uncalibrated_error_mm"] = dict(median=round(err[10000], 1), p95=round(err[19000], 1), note="before touch-off or tag calibration")
m = OBJECT_G/1e3; need = 3*m*(G+2)/(2*0.4); arm = (L_TOOL-X_GS)/1e3; R["grip"] = dict(needed_force_N=round(need, 1), jaw_torque_Nm=round(need*arm, 2), pct_of_rating=round(100*need*arm/RATED["STS3215"]), rated_force_N=round(RATED["STS3215"]/arm, 1), assumptions="friction 0.4, safety factor 3, 2 m/s2")
E_ = 1500.0; I = 2*(5*34**3/12); F = (OBJECT_G+218)/1e3*G; R["link_bending_mm"] = round(F*(2*150)**3/(3*E_*2*(4.5*28**3/12)), 2)
json.dump(R, open(ROOT/"calc/positioning.json", "w"), indent=1); print(json.dumps(R, indent=0))

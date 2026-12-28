"""TIWIZI v1 arm, editable CadQuery source. PROPOSED, UNBUILT.   python arm/arm.py -> arm/step/*.step, arm/masses.json
Member frames: origin on the joint axis, +X along the member, +Y along the servo drive horn, +Z = X x Y.
"""
import sys, pathlib, json, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import cadquery as cq
from kin import *
F = FIT
def box(x0, x1, y0, y1, z0, z1): return cq.Workplane("XY").box(x1-x0, y1-y0, z1-z0, centered=False).translate((x0, y0, z0))
def cy(r, y0, y1, x=0, z=0): return cq.Workplane("XZ", origin=(x, y0, z)).circle(r).extrude(-(y1-y0))
def cz(r, z0, z1, x=0, y=0): return cq.Workplane("XY", origin=(x, y, z0)).circle(r).extrude(z1-z0)
def cx(r, x0, x1, y=0, z=0): return cq.Workplane("YZ", origin=(x0, y, z)).circle(r).extrude(x1-x0)
def U(*ws):
    o = ws[0]
    for w in ws[1:]: o = o.union(w)
    return o
def C(w, *cs):
    for c in cs: w = w.cut(c)
    return w
# ---------------------------------------------------------------- servo (shaft on +Y, body towards -X)
def servo(idler=True):
    b = U(box(-SV_BACK, SV_FRONT, -14.4, 14.4, -SV_HALF, SV_HALF), box(-SV_BACK, -5.3, -SV_CASE, SV_CASE, -SV_HALF, SV_HALF), box(RAISE_D[0], RAISE_D[1], 0, RAISE_D[3], -RAISE_D[2], RAISE_D[2]),
        box(RAISE_I[0], RAISE_I[1], -RAISE_I[3], 0, -RAISE_I[2], RAISE_I[2]))
    for x, z in CASE_TOP: b = b.union(cy(2.1, 14.4, SV_CASE, x, z))
    for x, z in CASE_BOT: b = b.union(cy(2.1, -SV_CASE, -14.4, x, z))
    b = U(b, cy(HORN_R, 16.2, HORN_D), cy(4.5, 14.4, 16.2), cy(3, -15.6, -14.4))
    if idler: b = b.union(cy(HORN_R, -HORN_I, -15.6))
    b = b.union(box(-15.1, -13.1, -19.4, -14.4, -8.6, 8.6))
    for s in (1, -1):
        for u in (1, -1): b = C(b, cy(1.25, 15.0, 19, s*HORN_BC, u*HORN_BC), cy(1.25, -18, -15, s*HORN_BC, u*HORN_BC))
    for x, z in CASE_TOP: b = b.cut(cy(0.8, 8, 16, x, z))
    for x, z in CASE_BOT: b = b.cut(cy(0.8, -16, -8, x, z))
    return b
def horn_holes(face, out, sign, floor=3.6):
    """Four M3 clearance holes with counterbores that leave `floor` under the head; face = horn plane, out = outer face."""
    c = None
    for a in (1, -1):
        for b in (1, -1):
            x, z = a*HORN_BC, b*HORN_BC; y0, y1 = sorted((face-sign*1, out+sign*1)); h0, h1 = sorted((face+sign*floor, out+sign*1))
            t = cy(F["m3_clear"]/2, y0, y1, x, z).union(cy(F["m3_head"]/2, h0, h1, x, z)); c = t if c is None else c.union(t)
    return c.union(cy(3.6, *sorted((face-sign*1, out+sign*1))))        # centre screw access
def case_holes(pts, face, out, sign, floor=2.4):
    c = None
    for x, z in pts:
        t = cy(F["m2_clear"]/2, *sorted((face-sign*1, out+sign*1)), x, z).union(cy(F["m2_head"]/2, *sorted((face+sign*floor, out+sign*1)), x, z)); c = t if c is None else c.union(t)
    return c
CI = SV_CASE + F["servo_gap"]                                            # idler-side seat, leaves an assembly gap
def servo_seat(x0, h, plate_to, y_out_d, y_out_i):
    """Pads that hold a servo whose shaft is at x = 0. Drive side: thin pad (all four holes) + full plate up to plate_to. Idler side: far pair only."""
    d = box(x0, -4, SV_CASE, SV_CASE+2.4, -h, h).union(box(x0, plate_to, SV_CASE, y_out_d, -h, h))
    i = box(x0, plate_to, -y_out_i, -CI, -h, h)
    d = C(d, cy(HORN_R+0.8, 15, 40), case_holes(CASE_TOP, SV_CASE, y_out_d, 1)); i = C(i, case_holes(CASE_BOT[:2], -CI, -y_out_i, -1))
    return d, i
RELIEF = U(box(RAISE_D[0]-1, RAISE_D[1]+1, 10, RAISE_D[3]+0.3, -RAISE_D[2]-0.3, RAISE_D[2]+0.3), box(RAISE_I[0]-0.4, RAISE_I[1]+0.4, -RAISE_I[3]-0.4, -10, -RAISE_I[2]-0.3, RAISE_I[2]+0.3))
PLUGCUT = lambda x=0: box(x+PLUG[0]-0.8, x+PLUG[1]+0.8, -60, -10, -PLUG[2]-0.8, PLUG[2]+0.8).union(RELIEF.translate((x, 0, 0)))
# ---------------------------------------------------------------- base and turret
Z_YS = 31.0; Z_BR = 56.0; Z_DECK = 64.5; YT = SV_HALF
def base_housing():
    f = box(-65, 65, -65, 65, 0, 9).edges("|Z").fillet(8); w = box(-42, 42, -42, 42, 0, 64).edges("|Z").fillet(5)
    h = C(f.union(w), box(-37, 37, -37, 37, -1, 50), cz(30, 40, 60), cz(F["bearing_od"]/2, Z_BR, 70))
    for a in (1, -1):
        for b in (1, -1):
            h = h.union(box(*sorted((a*37.5, a*27)), *sorted((b*37.5, b*27)), 15.1, 50)).cut(cz(F["m3_insert"]/2, 10, 24, a*32, b*32))
            h = h.cut(cz(F["m6_clear"]/2, -1, 12, a*50, b*50))
    h = C(h, cz(30, 30, 60), cz(F["dowel6"]/2, -1, 12, -50, 25), cz(F["dowel6"]/2, -1, 12, 50, 25))
    return h.cut(box(-46, -36, -14, 14, -1, 14))                          # rear cable exit
def yaw_tray():
    t = C(box(-36.7, 36.7, -36.7, 36.7, 10.1, 15.1), cz(11, 0, 20), box(PLUG[0]-1.5, PLUG[1]+0.8, -PLUG[2]-1, PLUG[2]+1, 0, 20), box(RAISE_I[0]-0.4, RAISE_I[1]+0.4, -RAISE_I[2]-0.4, RAISE_I[2]+0.4, 13.0, 20))
    for x, y in CASE_BOT: t = C(t, cz(F["m2_clear"]/2, 0, 20, x, y), cz(F["m2_head"]/2, 0, 15.1-2.4, x, y))
    for a in (1, -1):
        for b in (1, -1): t = t.cut(cz(F["m3_clear"]/2, 0, 20, a*32, b*32))
    return t
def turret():
    XS, HS = X_SHOULDER, H_SHOULDER
    d = U(cz(F["bearing_id"]/2, Z_YS+HORN_D, Z_DECK), cz(27, Z_BR+7, Z_DECK), cz(36, Z_DECK, Z_DECK+7.5), box(0, XS+17, -21.1, 20.9, Z_DECK, Z_DECK+7.5))
    lo, up = Z_DECK+7, HS-19
    b = U(box(XS-16, XS+16, SV_CASE, 20.9, lo, up), box(XS-16, XS+16, -21.1, -CI, lo, up), box(XS-16.5, XS-12.7, -21.1, 20.9, lo, up), box(XS+12.7, XS+16.5, -21.1, 20.9, lo, up))
    b = b.union(box(XS-12.4, XS+12.4, SV_CASE, SV_CASE+2.4, up-1, HS-4))    # thin pad for the two upper case screws
    for sy in (1, -1): b = b.union(C(box(XS-16.5, XS-8, *sorted((sy*16.2, sy*27)), lo, up), cx(F['m3_insert']/2, XS-17, XS-10, sy*22.5, up-7), cx(F['m3_insert']/2, XS-17, XS-10, sy*22.5, lo+8)))
    t = U(d, b); sv = lambda w: w.rotate((0, 0, 0), (0, 1, 0), -90).translate((XS, 0, HS))
    t = C(t, sv(cy(HORN_R+0.8, 15, 30)), sv(cy(HORN_R+0.8, -30, -15)), sv(case_holes(CASE_TOP, SV_CASE, 20.9, 1)), sv(case_holes(CASE_BOT[:2], -CI, -21.1, -1)), sv(PLUGCUT()))
    top = Z_DECK+7.5
    for a in (1, -1):
        for c in (1, -1): t = C(t, cz(F["m3_clear"]/2, 40, 90, a*HORN_BC, c*HORN_BC), cz(F["m3_head"]/2, Z_YS+HORN_D+3.6, 90, a*HORN_BC, c*HORN_BC))
    return C(t, cz(3.6, 40, 90), cz(5.5, 40, 90, -16, 0))                 # centre screw; bus-cable hole beside the horn
def spring_mast():
    """Separate part, so the shoulder servo can slide in from above and the spring can be changed or removed."""
    XS, HS, lo, up = X_SHOULDER, H_SHOULDER, Z_DECK+7.5, H_SHOULDER-19; mx, mz = SPRING["mast"]
    m = U(box(8.5, XS-16.6, -27, 27, lo+0.3, up), box(8.5, 17.0, -13, 13, up+0.5, HS+mz+5), box(8.5, XS-16.6, -13, 13, up-1, up+1), box(8.5, XS+mx+5, -13, 13, HS+11.2, HS+mz+5))
    m = C(m, box(0, 60, -5.6, 5.6, HS+4, HS+40), cy(2.1, -20, 20, XS+mx, HS+mz))
    for sy in (1, -1):
        for z in (up-7, lo+8): m = C(m, cx(F["m3_clear"]/2, 0, 20, sy*22.5, z))
    return m
# ---------------------------------------------------------------- links
HU, HF, HY, TP = 17.0, 14.0, 11.0, 5.0
YD, YI = HORN_D, HORN_I                                                  # inner faces on the horns
def upper():
    e = L1-SV_BACK-1; pd = box(0, L1-26+11, YD, YD+TP, -HU, HU).union(cy(HU, YD, YD+TP)); pi = U(box(18, L1-26+11, -YI-TP, -YI, -HU, HU), box(0, 20, -YI-TP, -YI, -10.7, HU), cy(10.7, -YI-TP, -YI))
    cut = cy(13.0, -60, 60, L1); pd, pi = pd.cut(cut), pi.cut(cut)
    d, i = servo_seat(-SV_BACK-1, 13.4, -15, YD+TP, YI+TP); d, i = d.translate((L1, 0, 0)).cut(cut.intersect(box(0, 300, YD, 60, -40, 40))), i.translate((L1, 0, 0)).cut(cut)
    w = U(pd, pi, d, i)
    for z0, z1 in ((-HU, -HU+5), (HU-5, HU)): w = w.union(box(103, 112, -YI-1, YD+1, z0, z1))
    w = C(w, horn_holes(YD, YD+TP, 1), horn_holes(-YI, -YI-TP, -1), cy(2.1, -40, 40, SPRING["arm"][0], SPRING["arm"][1]), PLUGCUT(L1))
    w = C(w, box(26, 70, -60, 60, -9, 9), case_holes(CASE_TOP, SV_CASE, YD+TP, 1).translate((L1, 0, 0)), case_holes(CASE_BOT[:2], -CI, -YI-TP, -1).translate((L1, 0, 0)))
    for y0, y1 in ((YD-6, YD+1), (-YI-1, -YI+5.5)): w = w.union(C(cy(5, y0, y1, SPRING["arm"][0], SPRING["arm"][1]), cy(2.1, -40, 40, SPRING["arm"][0], SPRING["arm"][1])))   # spring-pin bosses keep the hook central
    return w
OD, OI = YD+8.0, YI+8.0                                                  # inner faces of the forearm's wide section
def fore():
    a = box(0, 62, OD, OD+4.5, -HF, HF).union(cy(HF, OD, OD+4.5)); b = box(0, 62, -OI-4.5, -OI, -HF, HF).union(cy(HF, -OI-4.5, -OI))
    a, b = a.union(cy(11, YD, OD+1)), b.union(cy(10.7, -OI-1, -YI))
    e = L2-26; c = box(54, e, YD, YD+TP, -HF, HF).union(box(54, 62, YD, OD+4.5, -HF, HF)); g = box(54, e, -YI-TP, -YI, -HF, HF).union(box(54, 62, -OI-4.5, -YI, -HF, HF))
    d, i = servo_seat(-SV_BACK-1, 13.4, -26, YD+TP, YI+TP); w = U(a, b, c, g, d.translate((L2, 0, 0)), i.translate((L2, 0, 0)))
    for x0 in (56, 100):
        for z0, z1 in ((-HF, -HF+4.5), (HF-4.5, HF)): w = w.union(box(x0, x0+8, -YI-1, YD+1, z0, z1))
    w = C(w, box(68, 96, -60, 60, -7.5, 7.5), box(20, 48, -60, 60, -7.5, 7.5), horn_holes(YD, OD+4.5, 1), horn_holes(-YI, -OI-4.5, -1), PLUGCUT(L2))
    return C(w, case_holes(CASE_TOP, SV_CASE, YD+TP, 1).translate((L2, 0, 0)), case_holes(CASE_BOT[:2], -CI, -YI-TP, -1).translate((L2, 0, 0)))
def roll_place(w): return w.rotate((0, 0, 0), (0, 0, 1), -90).rotate((0, 0, 0), (1, 0, 0), 90).translate((X_ROLL, 0, 0))   # shaft +Y -> +X, body -X -> +Z
def yoke():
    r = X_ROLL-SV_CASE; legs = U(box(0, r, YD, YD+4.5, -HY, HY), cy(HY, YD, YD+4.5), box(0, r, -YI-4.5, -YI, -6.5, 9), cy(10.7, -YI-4.5, -YI))
    p = box(r-5, r, -YI-4.5, YD+4.5, -12.4, 37).union(box(r-1, r+14, SV_HALF+0.4, SV_HALF+3.4, 12, 37)).union(box(r-1, r+14, -SV_HALF-3.4, -SV_HALF-0.4, 12, 37))
    w = C(U(legs, p), horn_holes(YD, YD+4.5, 1, 3.6), horn_holes(-YI, -YI-4.5, -1, 3.6), cx(HORN_R+0.8, r-9, r+1), roll_place(PLUGCUT()))
    for x, z in CASE_BOT[:2] + CASE_BOT[2:]: w = C(w, cx(F["m2_clear"]/2, r-9, r+1, z, -x), cx(F["m2_head"]/2, r-9, r-2.4, z, -x))
    return w
def flange_pattern(w, x, d, x1=None):
    for a in (1, -1):
        w = w.cut(cx(F["dowel3"]/2, x-1, x+FT+1, a*16, 0))
        for b in (1, -1): w = w.cut(cx(d/2, x-1, (x1 or x+FT)+1, a*TOOL_SQ/2, b*TOOL_SQ/2))
    return w
def flange_a():
    f = cq.Workplane("YZ", origin=(X_FA, 0, 0)).rect(FL, FL).extrude(FT).edges("|X").fillet(6)
    f = flange_pattern(f, X_FA, F["m3_clear"])
    for a in (1, -1):
        for b in (1, -1): f = C(f, cx(F["m3_clear"]/2, X_FA-1, X_FA+FT+1, a*HORN_BC, b*HORN_BC), cx(F["m3_head"]/2, X_FA+3.6, X_FA+FT+1, a*HORN_BC, b*HORN_BC))
    return f.cut(cx(3.6, X_FA-1, X_FA+FT+1))
def tool_blank():
    return flange_pattern(cq.Workplane("YZ", origin=(X_FB, 0, 0)).rect(FL, FL).extrude(FT).edges("|X").fillet(6), X_FB, F["m3_insert"])
def tool_pointer():
    p = tool_blank().union(cq.Workplane("YZ", origin=(X_FB+FT-1, 0, 0)).circle(12).workplane(offset=L_TOOL-X_FB-FT-20).circle(5).loft()); return p.cut(cx(2.05, L_TOOL-60, L_TOOL+5))
def pointer_pin(): return cx(2.0, L_TOOL-40, L_TOOL-6).union(cq.Workplane("YZ", origin=(L_TOOL-6, 0, 0)).circle(2).workplane(offset=6).circle(0.2).loft())
# ---------------------------------------------------------------- gripper: fixed jaw + one moving jaw directly on the servo horns
def grip_servo_place(w): return w.rotate((0, 0, 0), (0, 1, 0), -90).translate((X_GS, 0, Z_GS))      # body towards -Z
def gripper():
    b = tool_blank(); x0 = X_FB+FT-1; zb = Z_GS-SV_BACK-0.6
    seat = lambda w: grip_servo_place(w)
    d, i = servo_seat(-SV_BACK-0.6, SV_HALF+0.5, -14, SV_CASE+4.6, SV_CASE+4.6)
    w = U(b, seat(d), seat(i), box(x0, X_GS-10, SV_CASE, SV_CASE+4.6, zb, Z_GS-14), box(x0, X_GS-10, -SV_CASE-4.6, -CI, zb, Z_GS-14))
    j = box(x0, X_GS+SV_HALF+3, -SV_CASE-4.6, SV_CASE+4.6, zb-7, zb).union(box(X_GS+SV_HALF+0.4, JAW_TIP, -10, 10, -JAW_FACE-9, -JAW_FACE).edges("|Y and >X and <Z").chamfer(5))
    w = U(w, j, box(X_FB, X_FB+FT, -23, 23, 20, 36))       # camera ledge
    w = C(w, seat(cy(HORN_R+0.8, 15, 40)), seat(cy(12.2, -40, -15)), seat(PLUGCUT()), seat(case_holes(CASE_TOP, SV_CASE, SV_CASE+4.6, 1)), seat(case_holes(CASE_BOT[:2], -CI, -SV_CASE-4.6, -1)))
    w = flange_pattern(w, X_FB, F["m3_insert"]);
    for y in (-10, 10): w = w.cut(cx(F["m3_insert"]/2, X_FB-1, X_FB+FT+1, y, 29))
    return w
def jaw(phi=0.0):
    """Moving jaw drawn at the 30 mm (parallel) opening, then turned phi degrees open."""
    s = X_GS; w = U(cy(10.5, YD, YD+4.5), box(0, 24, YD, YD+4.5, -9, 8), cy(10.5, -YI-4.5, -YI), box(0, 24, -YI-4.5, -YI, -6.5, 8), box(17, 25, -YI-4.5, YD+4.5, -5, 8),
        box(17, JAW_TIP-s, -10, 10, -5, 4).edges("|Y and >X and >Z").chamfer(5))
    w = C(w, horn_holes(YD, YD+4.5, 1), horn_holes(-YI, -YI-4.5, -1)); return w.rotate((0, 0, 0), (0, 1, 0), -phi).translate((s, 0, Z_GS))
def opening_to_phi(op):
    """Jaw angle for a face-to-face opening measured at the grasp centre."""
    lo, hi = -40.0, 60.0; f = lambda p: JAW_FACE+Z_GS+(L_TOOL-X_GS)*math.sin(math.radians(p))-5*math.cos(math.radians(p))
    for _ in range(60):
        m = (lo+hi)/2; lo, hi = (m, hi) if f(m) < op else (lo, m)
    return (lo+hi)/2
def cam_bracket():
    b = box(X_FB-3.5, X_FB, -21, 21, 23, 38).union(box(-1.6, 1.6, -18, 18, 0, 36).rotate((0, 0, 0), (0, 1, 0), 25).translate((X_FB-1.8, 0, 36)))
    for y in (-10, 10): b = b.cut(cx(F["m3_clear"]/2, X_FB-5, X_FB+1, y, 29))
    for y in (-14, 14):
        for z in (4, 32): b = b.cut(cx(1.1, -5, 5, y, z).rotate((0, 0, 0), (0, 1, 0), 25).translate((X_FB-1.8, 0, 36)))
    return b
def camera(): return box(1.6, 3.2, -16, 16, 2, 34).union(cx(7.5, 3.2, 20, 0, 18)).rotate((0, 0, 0), (0, 1, 0), 25).translate((X_FB-1.8, 0, 36))
# ---------------------------------------------------------------- assembly
KIND = dict(printed=(.72, .81, .90), servo=(.22, .26, .32), metal=(.82, .83, .86), tool=(.80, .38, .14), cam=(.20, .45, .40), part=(.93, .73, .28))
def build(q1=0, q2=0, q3=0, q4=0, q5=0, opening=30.0, tool="gripper", part_at=None, coarse=False):
    S, E, W, _ = points((q2, q3, q4)); out = {}
    yaw = lambda w: w.rotate((0, 0, 0), (0, 0, 1), q1); put = lambda w, a, o: yaw(w.rotate((0, 0, 0), (0, 1, 0), -a).translate((o[0], 0, o[1])))
    out["base_housing"] = (base_housing(), "base", "printed"); out["yaw_tray"] = (yaw_tray(), "base", "printed")
    out["yaw_servo"] = (servo().rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0, Z_YS)), "base", "servo")
    out["yaw_bearing"] = (cz(32.5, Z_BR, Z_BR+7).cut(cz(25, Z_BR-1, Z_BR+8)), "base", "metal")
    out["turret"] = (yaw(turret()), "turret", "printed"); out["spring_mast"] = (yaw(spring_mast()), "turret", "printed"); out["shoulder_servo"] = (put(servo(), 90, S), "turret", "servo")
    out["upper_arm"] = (put(upper(), q2, S), "upper", "printed"); out["elbow_servo"] = (put(servo().translate((L1, 0, 0)), q2, S), "upper", "servo")
    _, _, L = spring_torque(q2); a = math.radians(q2); mx, mz = SPRING["mast"]; ax, az = SPRING["arm"][0]*math.cos(a), SPRING["arm"][0]*math.sin(a)
    ang = math.degrees(math.atan2(az-mz, ax-mx)); out["gravity_spring"] = (yaw(cx(4.76, 5, L-5).cut(cx(3.5, 4, L-4)).rotate((0, 0, 0), (0, 1, 0), -ang).translate((S[0]+mx, 0, S[1]+mz))), "spring", "metal")
    a = q2+q3; out["forearm"] = (put(fore(), a, E), "fore", "printed"); out["wrist_servo"] = (put(servo().translate((L2, 0, 0)), a, E), "fore", "servo")
    a += q4; ro = lambda w: w.rotate((0, 0, 0), (1, 0, 0), q5)
    out["wrist_yoke"] = (put(yoke(), a, W), "tool0", "printed"); out["roll_servo"] = (put(roll_place(servo(idler=False)), a, W), "tool0", "servo"); out["tool_flange_a"] = (put(ro(flange_a()), a, W), "tool", "tool")
    if tool == "gripper":
        out["gripper_body"] = (put(ro(gripper()), a, W), "tool", "tool"); out["gripper_servo"] = (put(ro(grip_servo_place(servo())), a, W), "tool", "servo")
        out["moving_jaw"] = (put(ro(jaw(opening_to_phi(opening))), a, W), "jaw", "tool"); out["cam_bracket"] = (put(ro(cam_bracket()), a, W), "tool", "cam"); out["wrist_camera"] = (put(ro(camera()), a, W), "tool", "servo")
    elif tool == "pointer": out["pointer"] = (put(ro(tool_pointer()), a, W), "tool", "tool"); out["pointer_pin"] = (put(ro(pointer_pin()), a, W), "tool", "metal")
    if part_at: r, y, z0 = part_at; out["part"] = (box(-PART[0]/2, PART[0]/2, -PART[1]/2, PART[1]/2, z0, z0+PART[2]).translate((r, 0, 0)).rotate((0, 0, 0), (0, 0, 1), y), "part", "part")
    return out
PRINTED = dict(base_housing=base_housing, yaw_tray=yaw_tray, turret=turret, spring_mast=spring_mast, upper_arm=upper, forearm=fore, wrist_yoke=yoke, tool_flange_a=flange_a, gripper_body=gripper, moving_jaw=jaw, cam_bracket=cam_bracket, tool_plate_blank=tool_blank, tool_pointer=tool_pointer)
def assembly(b, name="TIWIZI_v1_arm_PROPOSED_UNBUILT"):
    A = cq.Assembly(name=name)
    for n, (w, g, k) in b.items(): A.add(w, name=n, color=cq.Color(*KIND[k]))
    return A
def write_masses():
    m = {}
    for k, f, c in (("upper", upper, "x"), ("fore", fore, "x"), ("yoke", yoke, "x"), ("flange_a", flange_a, "x"), ("gripper", gripper, "x"), ("jaw", jaw, "x")):
        s = f(); v = sum(x.Volume() for x in s.solids().vals()); m[k] = [round(v*PETG*FILL, 1), round(sum(x.Volume()*x.Center().x for x in s.solids().vals())/v, 1)]
    json.dump(m, open(ROOT/"arm/masses.json", "w"), indent=1); return m
if __name__ == "__main__":
    print(write_masses()); out = ROOT/"arm/step"; out.mkdir(exist_ok=True)
    for n, f in PRINTED.items():
        s = f(); print(f"{n:18s} solids {s.solids().size()} valid {all(x.isValid() for x in s.solids().vals())} {sum(x.Volume() for x in s.solids().vals())*PETG:.0f} g solid"); cq.exporters.export(s, str(out/f"part_{n}.step"))
    for n, (r, z, y) in dict(pick_250=(250, 25, 0), place_190_yaw50=(190, 25, 50)).items(): assembly(build(y, *ik(r, z), part_at=(r, y, 0))).export(str(out/f"arm_{n}.step"))

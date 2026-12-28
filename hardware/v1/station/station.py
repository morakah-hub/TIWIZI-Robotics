"""Shared workstation: board, modules, camera frame, markers. PROPOSED, UNBUILT.   python station/station.py -> station/step/*.step"""
import sys, pathlib, json, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"arm")]
from arm import *
FR = json.load(open(ROOT/"station/frames.json")); BX, BY, BZ = BOARD
KIND.update(board=(.90, .84, .74), alu=(.80, .82, .85), module=(.55, .70, .62), marker=(.97, .97, .97), black=(.12, .12, .12), bin=(.62, .72, .80))
def nodes(): return [(x, y) for x in range(FR["grid"]["nodes_x"][0], FR["grid"]["nodes_x"][1]+1, 50) for y in range(FR["grid"]["nodes_y"][0], FR["grid"]["nodes_y"][1]+1, 50)]
def world(w, xy, yaw=0): return w.rotate((0, 0, 0), (0, 0, 1), yaw).translate((xy[0], xy[1], 0))
def dowel_nodes():
    s = set()
    for st in list(FR["stations"].values())+list(FR["modules"].values()):
        a = math.radians(st["yaw"])
        for x, y in FR["module_pattern"]["dowels_6mm"]: s.add((round(st["xy"][0]+x*math.cos(a)-y*math.sin(a)), round(st["xy"][1]+x*math.sin(a)+y*math.cos(a))))
    return sorted(s)
def board():
    b = box(-BX/2, BX/2, -BY/2, BY/2, -BZ, 0).edges("|Z").fillet(10)
    b = b.cut(cq.Workplane("XY", origin=(0, 0, -BZ-1)).pushPoints(nodes()).circle(FR["grid"]["hole_diameter"]/2).extrude(BZ+2))
    return b.cut(cq.Workplane("XY", origin=(0, 0, -12)).pushPoints(dowel_nodes()).circle(3.0).extrude(14))
def module(t=8.0, sx=120, sy=120):
    m = box(-sx/2, sx/2, -sy/2, sy/2, 0, t).edges("|Z").fillet(6)
    for x, y in FR["module_pattern"]["screws"]: m = C(m, cz(F["m6_clear"]/2, -1, t+1, x, y), cz(5.6, t-3.5, t+1, x, y))
    for x, y in FR["module_pattern"]["dowels_6mm"]: m = m.cut(cz(F["dowel6"]/2, -1, t+1, x, y))
    return m
def nest():
    m = module(10)
    for x in (-25, 25):
        for y in (-25, 25): m = C(m, box(x-15.5, x+15.5, y-15.5, y+15.5, 4, 11))
    return m
def insertion():
    """Square holes with 1.5, 1.0, 0.6 and 0.3 mm total clearance on the 30 mm part."""
    m = module(8).union(box(-40, 40, -40, 40, 7, 30))
    for (x, y), c in zip(((-19, 19), (19, 19), (-19, -19), (19, -19)), (1.5, 1.0, 0.6, 0.3)): h = (30+c)/2; m = m.cut(box(x-h, x+h, y-h, y+h, 8, 31))
    return m
def handoff_stand():
    """Free-standing baton socket (30 mm round, 100 mm long, so both arms can grip it from their own headings) and a flat transfer pad."""
    m = module(8).union(box(-21, 21, 21, 58, 7, 24)); return C(m, cz(15.4, 8, 25, 0, 39.5), box(-35, 35, -45, 15, 6.5, 9))
def bin_():
    m = module(8); w = box(-58, 58, -42, 42, 7, 40).edges("|Z").fillet(4).cut(box(-55.6, 55.6, -39.6, 39.6, 8, 41)); return m.union(w)
def marker_tile():
    t = box(-60, 60, -37, 37, 0, 5).edges("|Z").fillet(5); return C(t, *[cz(F["m6_clear"]/2, -1, 6, x, 0) for x in (-50, 50)])
def tag_black(): return box(-30, 30, -30, 30, 5, 5.2)
def tool_tag(): return tool_blank().union(box(X_FB+FT-1, X_FB+FT+4, -28, 28, -28, 28))
def so101_adapter():
    """Lets an SO-101 use the same station: its pan axis lands on the station origin, facing +X. Hole positions measured from Base_SO101.step and the pan axis from the published MuJoCo model."""
    m = box(-65, 65, -65, 65, 0, 10).edges("|Z").fillet(6)
    for x, y in FR["module_pattern"]["screws"]: m = C(m, cz(F["m6_clear"]/2, -1, 11, x, y), cz(5.6, 3.5, 11, x, y))
    m = m.cut(cz(F["dowel6"]/2, -1, 11, 50, 25))
    for u, v in ((17.3, 31.75), (17.3, -31.75), (-52.5, 27.8), (-52.5, -27.8)): m = m.cut(cz(2.8, 2, 11, u, v))       # M4 heat-set inserts, 5.6 mm
    return m
# ---- camera frame, 20 x 20 mm slot extrusion
def ext(l):
    e = cq.Workplane("XY").rect(20, 20).extrude(l)
    for a in range(4): e = e.cut(box(7, 11, -3.1, 3.1, -1, l+1).rotate((0, 0, 0), (0, 0, 1), 90*a))
    return e.cut(cz(2.1, -1, l+1))
UP, XB, YB = 650.0, 780.0, 250.0
def foot():
    f = box(-32, 32, -114, 32, 0, 8).edges("|Z").fillet(5).union(box(-16, 16, -16, 16, 7, 60)); f = C(f, box(-10.15, 10.15, -10.15, 10.15, -1, 61))
    for y in (-50, -100): f = f.cut(cz(F["m6_clear"]/2, -1, 9, 0, y))
    return C(f, cx(2.7, -20, 20, 0, 25), cx(2.7, -20, 20, 0, 48), cy(2.7, -20, 20, 0, 36))
def cam_clamp():
    c = C(box(-22, 22, -4, 0, -20, 20), cy(2.7, -5, 1, -14, 0), cy(2.7, -5, 1, 14, 0)); e = U(box(-3, 3, -26, -3, -14, 14), cx(14, -3, 3, -26, 0)); e = e.cut(cx(1.7, -4, 4, -26, 0))
    for a in range(0, 360, 15): e = e.cut(cx(1.1, -4, 4, -26+10.5*math.cos(math.radians(a)), 10.5*math.sin(math.radians(a))))
    return c.union(e)
def cam_plate(tilt=0):
    p = U(box(3.2, 7.2, -8, 14, -8, 8), cx(14, 3.2, 7.2), box(-18, 18, 0, 3, -18, 18).translate((0, -20, 0)), box(3.2, 7.2, -20, 0, -8, 8)); p = C(p, cx(1.7, 0, 10), cx(1.1, 0, 10, 10.5, 0), cy(9, -25, -10))
    for x in (-14, 14):
        for z in (-14, 14): p = p.cut(cy(1.1, -25, -10, x, z))
    return p.rotate((0, 0, 0), (1, 0, 0), tilt).translate((0, -26, 0))
def aim(s, xy, z, pitch=-90.0, roll=0.0, op=30.0, back=0.0):
    """Joint pose that puts station s's grasp centre over a world point."""
    st = FR["stations"][s]; a = math.radians(st["yaw"]); dx, dy = xy[0]-st["xy"][0], xy[1]-st["xy"][1]; x, y = dx*math.cos(a)+dy*math.sin(a), -dx*math.sin(a)+dy*math.cos(a)
    q = ik(math.hypot(x, y)-back, z, pitch); q1 = math.degrees(math.atan2(y, x)); r5 = q1 if roll == "square" else roll     # "square": jaws close along the station x axis
    return dict(q=(q1, *q, r5), op=op, ok=bool(q) and in_limits(q))
def handoff_poses(dz=27.0, zc=183.0):
    p = FR["handoff_point"]["xyz"]; return {"S1": aim("S1", p[:2], zc-dz, 0, 90, 30), "S2": aim("S2", p[:2], zc+dz, 0, 90, 30)}
def workstation(arms=2, poses=None, tools=None, parts=True, frame=True):
    o = {"board": (board(), "station", "board")}
    use = [("nest", nest), ("bin", bin_), ("handoff", handoff_stand)] + ([("insertion", insertion), ("bin_b", bin_)] if arms == 2 else [])
    for n, f in use: m = FR["modules"][n]; o["module_"+n] = (world(f(), m["xy"], m["yaw"]), "station", "bin" if "bin" in n else "module")
    for i, xy in FR["tags"]["board"].items(): o[f"marker_tile_{i}"] = (world(marker_tile(), xy), "station", "marker"); o[f"tag_{i}"] = (world(tag_black(), xy), "station", "black")
    if parts:
        x, y = FR["modules"]["nest"]["xy"]
        for k, (dx, dy) in enumerate(((-25, -25), (25, -25), (-25, 25))): o[f"block_{k}"] = (box(-15, 15, -15, 15, 4, 44).translate((x+dx, y+dy, 0)), "parts", "part")
        o["baton"] = (cz(15, 8, 108, 0, 39.5), "parts", "part")
    if frame:
        for s, x in (("l", -400), ("r", 400)): o["foot_"+s] = (foot().translate((x, YB, 0)), "frame", "printed"); o["upright_"+s] = (ext(UP).translate((x, YB, 0)), "frame", "alu")
        o["crossbar"] = (ext(XB).rotate((0, 0, 0), (0, 1, 0), 90).translate((-XB/2, YB, UP-20)), "frame", "alu"); o["boom"] = (ext(270).rotate((0, 0, 0), (1, 0, 0), 90).translate((0, YB-10, UP-20)), "frame", "alu")
        top = lambda w: w.rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 10, UP-30)); o["overhead_mount"] = (top(cam_clamp()), "frame", "cam"); o["overhead_plate"] = (top(cam_plate()), "frame", "cam")
        side = lambda w: w.rotate((0, 0, 0), (0, 0, 1), -62).translate((388, YB-14, 420)); o["side_mount"] = (side(cam_clamp()), "frame", "cam"); o["side_plate"] = (side(cam_plate(35)), "frame", "cam")
    poses = poses or {"S1": aim("S1", (-76.5, -125), 90, roll="square", op=38), "S2": aim("S2", (100, 150), 125, roll="square", op=38)}
    for s in ("S1", "S2")[:arms]:
        st = FR["stations"][s]; p = poses[s]
        for n, (w, g, k) in build(*p["q"], opening=p.get("op", 30), tool=p.get("tool", "gripper")).items(): o[f"{st['arm_id']}_{n}"] = (world(w, st["xy"], st["yaw"]), f"{st['arm_id']}_{g}", k)
    return o
def fit_coupon():
    """Print first. Top row, left to right: M3 insert holes 3.9 4.0 4.1 4.2, 3 mm dowel holes 3.0 3.1 3.2, M2 clearance 2.3 2.4 2.5; slots grip the servo case at 31.9, 32.1, 32.3 mm; the arc is a 65.1 mm bearing seat; the ring takes a servo horn."""
    c = box(0, 116, 0, 60, 0, 6)
    for i, d in enumerate((3.9, 4.0, 4.1, 4.2, 3.0, 3.1, 3.2, 2.3, 2.4, 2.5)): c = c.cut(cz(d/2, -1, 7, 8+11*i, 52))
    for i, g in enumerate((31.9, 32.1, 32.3)): x = 4+37.5*i; c = c.union(box(x, x+34.2+2.5, 2, 12, 5, 14)).cut(box(x+2.2, x+2.2+g, 1, 13, 6, 15))
    c = c.cut(cz(FIT["bearing_od"]/2, 3, 7, 58, -6)) if False else c
    for a in (1, -1):
        for b in (1, -1): c = c.cut(cz(FIT["m3_clear"]/2, -1, 7, 18+a*HORN_BC, 32+b*HORN_BC))
    c = c.cut(cz(3.6, -1, 7, 18, 32)); return c.union(cz(36, 0, 6, 160, 30).cut(cz(FIT["bearing_od"]/2, -1, 7, 160, 30))).union(box(112, 128, 25, 35, 0, 3))
PARTS = dict(fit_coupon=fit_coupon, board=board, module_blank=module, module_nest=nest, module_insertion=insertion, module_handoff=handoff_stand, module_bin=bin_, marker_tile=marker_tile, tool_tag=tool_tag, so101_adapter=so101_adapter, camera_foot=foot, camera_clamp=cam_clamp, camera_plate=cam_plate)
if __name__ == "__main__":
    out = ROOT/"station/step"; out.mkdir(exist_ok=True)
    for n, f in PARTS.items(): s = f(); print(f"{n:18s} solids {s.solids().size()} valid {all(x.isValid() for x in s.solids().vals())} {sum(x.Volume() for x in s.solids().vals())*PETG:.0f} g if PETG"); cq.exporters.export(s, str(out/f"part_{n}.step"))
    cq.exporters.exportDXF(board().faces(">Z").wires() if False else cq.Workplane("XY").rect(BX, BY).extrude(1).cut(cq.Workplane("XY").pushPoints(nodes()).circle(4).extrude(1)).cut(cq.Workplane("XY").pushPoints(dowel_nodes()).circle(3).extrude(1)).section(0.5), str(ROOT/"station/board_drill_pattern.dxf"))
    for a in (1, 2): assembly(workstation(a), f"TIWIZI_v1_station_{a}arm_PROPOSED_UNBUILT").export(str(out/f"station_{a}_arm.step")); print("station", a)

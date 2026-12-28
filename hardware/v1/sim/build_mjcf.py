"""MuJoCo model of the workstation from the same parameters and CAD. Writes sim/meshes/*.stl, sim/station_1arm.xml, sim/station_2arm.xml.
Servo dynamics (damping, friction loss, armature, kp) are the values published for the STS3215 in the SO-101 model; they were NOT measured on this arm."""
import sys, pathlib, json, math
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT/"arm"), str(ROOT/"station")]
import numpy as np, station as st; from station import *
MESH = ROOT/"sim/meshes"; MESH.mkdir(exist_ok=True, parents=True)
KP, DAMP, FRIC, ARM = 17.8, 0.60, 0.052, 0.028                           # N·m/rad, N·m·s/rad, N·m, kg·m2: SO-101 published model
fmt = lambda v: " ".join(f"{x:.6g}" for x in v)
def props(items, lumps=()):
    """items: (workplane, grams); lumps: (grams, (x,y,z) mm). Returns mass kg, com m, full inertia about the com kg·m2."""
    M, S, parts = 0.0, np.zeros(3), []
    for w, g in items:
        V = sum(s.Volume() for s in w.solids().vals())
        for s in w.solids().vals():
            m = g/1e3*s.Volume()/V; c = np.array(s.Center().toTuple())/1e3; I = np.array(cq.Shape.matrixOfInertia(s))*1e-6*(g/1e3/V)*1.0
            parts.append((m, c, I)); M += m; S += m*c
    for g, c in lumps: c = np.array(c)/1e3; parts.append((g/1e3, c, np.eye(3)*1e-9)); M += g/1e3; S += g/1e3*c
    C0 = S/M; J = np.zeros((3, 3))
    for m, c, I in parts: d = c-C0; J += I+m*(d@d*np.eye(3)-np.outer(d, d))
    return M, C0, J
def inertial(p): M, c, J = p; return f'<inertial pos="{fmt(c)}" mass="{M:.6g}" fullinertia="{fmt((J[0,0], J[1,1], J[2,2], J[0,1], J[0,2], J[1,2]))}"/>'
def stl(name, ws): cq.exporters.export(cq.Workplane(obj=cq.Compound.makeCompound([s for w in ws for s in w.solids().vals()])), str(MESH/f"{name}.stl"), tolerance=0.15, angularTolerance=0.4)
pg = lambda w: sum(s.Volume() for s in w.solids().vals())*PETG*FILL
def arm_bodies():
    sg = lambda j: SERVO_G[JOINT_SERVO[j]]; S = (X_SHOULDER, 0, H_SHOULDER); up = lambda w: w.rotate((0, 0, 0), (0, 1, 0), -90)
    B = {}
    b = [base_housing(), yaw_tray(), servo().rotate((0, 0, 0), (1, 0, 0), 90).translate((0, 0, Z_YS))]; B["base"] = (b, [pg(b[0]), pg(b[1]), sg("q1")], [])
    t = [turret(), spring_mast(), up(servo()).translate(S)]; B["turret"] = (t, [pg(t[0]), pg(t[1]), sg("q2")], [])
    u = [upper(), servo().translate((L1, 0, 0))]; B["upper"] = (u, [pg(u[0]), sg("q3")], [(SCREWS_G, (L1, 0, 0)), (CABLE_G, (L1, 0, 0))])
    f = [fore(), servo().translate((L2, 0, 0))]; B["fore"] = (f, [pg(f[0]), sg("q4")], [(SCREWS_G, (L2, 0, 0))])
    w = [yoke(), roll_place(servo(idler=False))]; B["wrist"] = (w, [pg(w[0]), sg("q5")], [(SCREWS_G/2, (40, 0, 0))])
    g = [flange_a(), gripper(), grip_servo_place(servo()), cam_bracket(), camera()]; B["gripper"] = (g, [pg(g[0]), pg(g[1]), sg("grip"), pg(g[3]), CAM_G-pg(g[3])], [(SCREWS_G, (65, 0, 0))])
    j = [jaw(0).translate((-X_GS, 0, -Z_GS))]; B["jaw"] = (j, [pg(j[0])], [])
    return B
def geom(kind, a, b, extra=""):                                          # box from two corners in mm
    c = [(x+y)/2e3 for x, y in zip(a, b)]; h = [abs(y-x)/2e3 for x, y in zip(a, b)]; return f'<geom class="{kind}" type="box" pos="{fmt(c)}" size="{fmt(h)}" {extra}/>'
def arm_xml(i, xy, yaw, spring=True):
    P = PROPS; p = f"{i}_"; m = lambda b: f'<geom class="visual" mesh="{b}" material="{ {"gripper": "tool", "jaw": "tool"}.get(b, "printed") }"/>'
    rng = lambda j: 'range="%g %g"' % LIMITS[j]; J = lambda n, ax, r: f'<joint name="{p}{n}" axis="{ax}" {r} class="servo"/>'
    lo, hi = opening_to_phi(0), opening_to_phi(70); ax, az = SPRING["arm"]; mx, mz = SPRING["mast"]
    return f'''
    <body name="{p}base" pos="{fmt((xy[0]/1e3, xy[1]/1e3, 0))}" euler="0 0 {yaw}">{inertial(P["base"])}{m("base")}{geom("col", (-65, -65, 0), (65, 65, 9))}{geom("col", (-42, -42, 9), (42, 42, 64))}
     <body name="{p}turret" pos="0 0 0">{J("shoulder_pan", "0 0 1", rng("q1"))}{inertial(P["turret"])}{m("turret")}{geom("col", (8, -27, 66), (47, 27, 160))}<site name="{p}mast" pos="{fmt(((X_SHOULDER+mx)/1e3, 0, (H_SHOULDER+mz)/1e3))}" size=".002"/>
      <body name="{p}upper" pos="{fmt((X_SHOULDER/1e3, 0, H_SHOULDER/1e3))}">{J("shoulder_lift", "0 -1 0", rng("q2"))}{inertial(P["upper"])}{m("upper")}{geom("col", (20, -23, -17), (160, 24, 17))}<site name="{p}springpin" pos="{fmt((ax/1e3, 0, az/1e3))}" size=".002"/>
       <body name="{p}fore" pos="{L1/1e3} 0 0">{J("elbow_flex", "0 -1 0", rng("q3"))}{inertial(P["fore"])}{m("fore")}{geom("col", (-12, -31, -14), (160, 32, 14))}
        <body name="{p}wrist" pos="{L2/1e3} 0 0">{J("wrist_flex", "0 -1 0", rng("q4"))}{inertial(P["wrist"])}{m("wrist")}{geom("col", (20, -23, -12), (59, 24, 37))}
         <body name="{p}gripper" pos="0 0 0">{J("wrist_roll", "1 0 0", rng("q5"))}{inertial(P["gripper"])}{m("gripper")}{geom("col", (60, -23, -23), (72, 23, 36))}{geom("col", (72, -21, -23), (97, 21, 31))}{geom("finger", (100, -10, -24), (JAW_TIP, 10, -15))}
          <site name="{p}grasp" pos="{L_TOOL/1e3} 0 0" size=".003"/><camera name="{p}wrist_cam" pos="{fmt(CAMP)}" xyaxes="{CAMX}" fovy="52"/>
          <body name="{p}jaw" pos="{fmt((X_GS/1e3, 0, Z_GS/1e3))}"><joint name="{p}gripper" axis="0 -1 0" range="{lo:.2f} {hi:.2f}" class="servo"/>{inertial(P["jaw"])}{m("jaw")}{geom("finger", (17, -10, -5), (JAW_TIP-X_GS, 10, 4))}</body>
         </body></body></body></body></body></body>''' , (f'<spatial name="{p}spring" stiffness="{SPRING["rate"]*1e3*SPRING["n"]:g}" springlength="{(SPRING["L0"]-SPRING["F0"]/SPRING["rate"])/1e3:.5f}" width=".0045" rgba=".8 .8 .82 1"><site site="{p}mast"/><site site="{p}springpin"/></spatial>' if spring else ""), "".join(
        f'<position name="{p}{n}" joint="{p}{n}" class="servo"/>' for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")), "".join(f'<exclude body1="{p}{a}" body2="{p}{b}"/>' for a, b in (("base", "turret"), ("base", "upper"), ("turret", "upper"), ("upper", "fore"), ("fore", "wrist"), ("wrist", "gripper"), ("fore", "gripper"), ("wrist", "jaw")))
_c = math.radians(25); _u = lambda x, z: ((X_FB-1.8)/1e3+(x*math.cos(_c)+z*math.sin(_c))/1e3, 0, .036+(-x*math.sin(_c)+z*math.cos(_c))/1e3)
CAMP = _u(21, 18); _f = np.array([math.cos(_c), 0, -math.sin(_c)]); _x = np.array([0, 1.0, 0]); CAMX = fmt(list(_x)+list(np.cross(-_f, _x)))
def scene(arms, spring=True, name=None):
    X = [arm_xml(st.FR["stations"][s]["arm_id"], st.FR["stations"][s]["xy"], st.FR["stations"][s]["yaw"], spring) for s in ("S1", "S2")[:arms]]; w = ""
    use = ["nest", "bin", "handoff"]+(["insertion", "bin_b"] if arms == 2 else [])
    for n in use:
        x, y = st.FR["modules"][n]["xy"]; msh = "bin" if "bin" in n else n; w += f'<geom class="visual" mesh="mod_{msh}" pos="{x/1e3} {y/1e3} 0" material="module"/>'; k = lambda a, b: geom("col", (a[0]+x, a[1]+y, a[2]), (b[0]+x, b[1]+y, b[2]))
        if n == "nest":
            w += k((-60, -60, 0), (60, 60, 4))
            for a in ((-60, -60, 60, -40.5), (-60, 40.5, 60, 60), (-60, -9.5, 60, 9.5), (-60, -40.5, -40.5, 40.5), (40.5, -40.5, 60, 40.5), (-9.5, -40.5, 9.5, 40.5)): w += k((a[0], a[1], 4), (a[2], a[3], 10))
        elif "bin" in n:
            w += k((-60, -60, 0), (60, 60, 8))
            for a in ((-58, -42, 58, -39.6), (-58, 39.6, 58, 42), (-58, -42, -55.6, 42), (55.6, -42, 58, 42)): w += k((a[0], a[1], 8), (a[2], a[3], 40))
        else: w += k((-60, -60, 0), (60, 60, 6.5 if n == "handoff" else 8))
        if n == "handoff":
            for a in ((-21, 21, 21, 24), (-21, 55, 21, 58), (-21, 24, -15.5, 55), (15.5, 24, 21, 55)): w += k((a[0], a[1], 6.5), (a[2], a[3], 24))
    for i, (x, y) in st.FR["tags"]["board"].items(): w += geom("col", (x-60, y-37, 0), (x+60, y+37, 5), 'rgba=".97 .97 .97 1"')+f'<geom type="box" class="visual" pos="{x/1e3} {y/1e3} .0051" size=".0375 .0375 .0002" material="tag{i}"/>'
    for s, x in (("l", -400), ("r", 400)): w += geom("col", (x-10, 240, 0), (x+10, 260, 650), 'material="alu"')
    w += geom("col", (-390, 240, 630), (390, 260, 650), 'material="alu"')+geom("col", (-10, -30, 630), (10, 240, 650), 'material="alu"')
    blocks = "".join(f'<body name="block_{k}" pos="{(-100+a)/1e3} {(-150+b)/1e3} .0241"><freejoint/><geom type="box" size=".015 .015 .02" mass=".097" rgba=".93 .73 .28 1" class="obj"/></body>' for k, (a, b) in enumerate(((-25, -25), (25, -25), (-25, 25))))
    blocks += '<body name="baton" pos="0 .0395 .0581"><freejoint/><geom type="cylinder" size=".015 .05" mass=".05" rgba=".93 .73 .28 1" class="obj"/></body>'
    c = st.FR["cameras"]; o, fr = c["overhead"], c["side"]; f = np.array(fr["look_at"], float)-np.array(fr["xyz"], float); f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    xml = f'''<mujoco model="tiwizi_v1_{arms}arm_proposed_unbuilt">
 <compiler angle="degree" meshdir="meshes" texturedir="../markers" autolimits="true"/><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
 <visual><global offwidth="1920" offheight="1080"/><headlight ambient=".45 .45 .45" diffuse=".4 .4 .4" specular="0 0 0"/><map znear=".02"/></visual>
 <default><joint damping="{DAMP}" frictionloss="{FRIC}" armature="{ARM}"/><default class="servo"><joint damping="{DAMP}" frictionloss="{FRIC}" armature="{ARM}"/><position kp="{KP}" forcerange="{-RATED["STS3215"]:.3f} {RATED["STS3215"]:.3f}" ctrlrange="-6.3 6.3"/></default>
  <default class="visual"><geom contype="0" conaffinity="0" group="2" type="mesh" mass="0"/></default><default class="col"><geom group="3" rgba=".7 .7 .7 .4" mass="0"/></default>
  <default class="finger"><geom group="3" friction="0.4 .02 .001" condim="4" mass="0" solref=".004 1"/></default><default class="obj"><geom friction="0.4 .01 .0005" condim="4" solref=".004 1"/></default></default>
 <asset><material name="printed" rgba=".72 .81 .90 1"/><material name="tool" rgba=".80 .38 .14 1"/><material name="module" rgba=".55 .70 .62 1"/><material name="alu" rgba=".75 .77 .8 1"/><material name="ply" rgba=".88 .81 .69 1"/>
  {"".join(f'<mesh name="{b}" file="{b}.stl" scale=".001 .001 .001"/>' for b in ("base", "turret", "upper", "fore", "wrist", "gripper", "jaw", "mod_nest", "mod_bin", "mod_handoff", "mod_insertion"))}
  {"".join(f'<texture name="tag{i}" type="2d" file="tag_{i}.png"/><material name="tag{i}" texture="tag{i}" texuniform="false"/>' for i in st.FR["tags"]["board"])}</asset>
 <worldbody><light pos="0 -.5 1.6" dir="0 .3 -1" diffuse=".5 .5 .5"/><geom name="board" type="box" size=".45 .3 .009" pos="0 0 -.009" material="ply"/>
  <camera name="overhead" pos="{fmt([v/1e3 for v in o["xyz"]])}" xyaxes="1 0 0 0 1 0" fovy="52.2"/><camera name="side" pos="{fmt([v/1e3 for v in fr["xyz"]])}" xyaxes="{fmt(list(r)+list(u))}" fovy="52.2"/>
  {w}{blocks}{"".join(x[0] for x in X)}
 </worldbody><tendon>{"".join(x[1] for x in X)}</tendon><actuator>{"".join(x[2] for x in X)}</actuator><contact>{"".join(x[3] for x in X)}</contact></mujoco>'''
    if not spring: xml = xml.replace("<tendon></tendon>", "")
    f = ROOT/f"sim/{name or f'station_{arms}arm'}.xml"; f.write_text(xml); return f
BOD = arm_bodies(); PROPS = {k: props(list(zip(v[0], v[1])), v[2]) for k, v in BOD.items()}
if __name__ == "__main__":
    for k, v in BOD.items(): stl(k, v[0])
    for n, f in (("nest", nest), ("bin", bin_), ("handoff", handoff_stand), ("insertion", insertion)): stl("mod_"+n, [f()])
    scene(1); scene(2); print({k: round(v[0]*1e3) for k, v in PROPS.items()})

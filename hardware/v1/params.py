"""TIWIZI-Hardware-v1: single source of dimensions, masses and ratings. PROPOSED, UNBUILT.
Units: mm, g, degrees, N·m unless a name says otherwise. v0 is untouched and is not imported.

Arm frame: origin on the board top at the yaw axis, X forward, Z up, Y left. All arms are identical (no mirrored parts).
Joints: q1 yaw; q2 upper arm above horizontal; q3 forearm relative to upper arm (0 straight, negative folds down);
q4 tool relative to forearm; q5 roll about the tool axis; grip opening in mm. Tool angle = q2+q3+q4, -90 = straight down.
Joint order matches LeRobot's SO-101 naming: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
"""
G = 9.81; KGCM = 0.0980665

# ---- arm geometry
X_SHOULDER, H_SHOULDER = 30.0, 150.0 # shoulder axis ahead of the yaw axis, and above the board
L1, L2 = 150.0, 150.0
L_TOOL = 140.0                       # wrist axis -> grasp centre
R_WORK = 250.0                       # nominal working radius
R_MAX = 270.0                        # limit with an STS3215 shoulder and 100 g; an STS3250 raises it to 300 (calc/loads.json)
Z_GRASP, Z_LIFT = 25.0, 100.0
PART = (30.0, 30.0, 40.0)
LIMITS = {"q1": (-150, 150), "q2": (8, 100), "q3": (-140, 0), "q4": (-105, 72), "q5": (-150, 150)}

# ---- servo envelope, measured from STEP/SO100/STS3215_03a.step in TheRobotStudio/SO-ARM100 (Apache-2.0), origin on the shaft axis
SV_BACK, SV_FRONT, SV_HALF = 35.2, 10.2, 12.4       # body extent behind / ahead of the shaft, half width
SV_CASE = 15.9                                      # case boss faces at +/-15.9 along the shaft
HORN_D, HORN_I, HORN_R = 18.7, 17.7, 10.0           # drive-horn face +18.7, idler-horn face -17.7, horn radius
HORN_BC = 4.95                                      # four M3 holes at (+/-4.95, +/-4.95)
CASE_TOP = ((-29.0, 10.25), (-29.0, -10.25), (-8.3, 10.25), (-8.3, -10.25))     # M2 case holes, drive side (x behind shaft, lateral)
CASE_BOT = ((-32.8, 10.25), (-32.8, -10.25), (-8.3, 10.25), (-8.3, -10.25))     # M2 case holes, idler side
PLUG = (-17.5, -11.0, 9.5, 24.5)                    # plug envelope on the idler side: x0, x1, half width, reach along shaft

RAISE_D = (-34.9, -8.5, 7.2, 17.3)                   # raised panel on the drive side: x0, x1, half width, height
RAISE_I = (-30.1, -17.4, 9.4, 17.7)                 # raised panel on the idler side

# ---- masses (g). Printed parts are replaced by CAD volumes in calc/loads.py when arm/masses.json exists
SERVO_G = {"STS3215": 55.0, "STS3250": 74.5}
JOINT_SERVO = {"q1": "STS3215", "q2": "STS3215", "q3": "STS3215", "q4": "STS3215", "q5": "STS3215", "grip": "STS3215"}
RATED = {"STS3215": 10*KGCM, "STS3250": 16*KGCM}
STALL = {"STS3215": 30*KGCM, "STS3250": 50*KGCM}
OBJECT_G, CAM_G, CABLE_G, SCREWS_G = 100.0, 20.0, 25.0, 6.0      # object; wrist camera with bracket; cables at the elbow; screws per joint
UNC = 0.15                          # all non-servo, non-object masses +/-15 %
ALPHA = 5.0                         # rad/s^2 peak joint acceleration allowance
LIMIT_FRAC = 0.80                   # v1 rule: design torque (static + acceleration + mass error) must stay under 80 % of rating
BACKLASH_DEG, COUNT_DEG = 0.5, 360/4096
PETG = 1.28e-3                      # g/mm3
FILL = 0.80                         # assumed effective fill for 4 walls, 40 % infill

# ---- gravity-assist spring at the shoulder (extension spring in the centre plane)
SPRING = dict(mast=(-13.0, 16.0), arm=(96.0, 7.0), L0=76.2, rate=0.660, F0=14.2, n=1)  # Zoro 1NAN1: 3 in free, 3.77 lb/in; F0 inferred from its load rating
SPRING_MAX_L = 122.2                # extended length at the elastic limit

# ---- fits (mm, on diameter or width), confirm on the fit coupon first
FIT = dict(m3_clear=3.4, m3_head=6.0, m3_insert=4.0, m2_clear=2.4, m2_head=4.4, dowel3=3.1, dowel6=6.1, m6_clear=6.6, servo_gap=0.3, bearing_od=65.1, bearing_id=49.9)

# ---- workstation
PITCH = 50.0                        # M6 grid
BOARD = (900.0, 600.0, 18.0)

# ---- tool stack along the tool axis from the wrist axis (mm)
X_ROLL = 41.0                       # roll-servo shaft centre plane
X_FA = X_ROLL + HORN_D              # tool flange A sits on the roll drive horn
FT = 6.0; FL = 46.0; TOOL_SQ = 32.0 # flange thickness, size, screw square
X_FB = X_FA + FT                    # tool plate B (part of every tool)
X_GS, Z_GS = X_FB + FT + SV_HALF + 0.5, 20.0      # gripper servo shaft in the tool frame
JAW_TIP = 150.0                     # fingertip distance from the wrist axis
JAW_FACE = 15.0                     # fixed-jaw face is at z = -15; jaws are parallel at a 30 mm opening

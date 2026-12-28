"""TIWIZI-Hardware-v0: single source of dimensions, masses and ratings.
Units: mm, g, degrees, N·m. Every script imports this file. PROPOSED, UNBUILT.
Joint convention (side view, x forward, z up, table top z = 0):
  q1 base yaw; q2 upper-arm elevation from horizontal; q3 forearm relative to upper arm
  (0 = straight, negative = folded down); q4 tool relative to forearm. Tool angle = q2+q3+q4, -90 = straight down.
"""
G = 9.81
KGCM = 0.0980665            # N·m per kgf·cm

# ---- geometry (mm)
H_SHOULDER = 150.0          # shoulder pitch axis above table
L1 = 165.0                  # shoulder axis -> elbow axis
L2 = 165.0                  # elbow axis -> wrist pitch axis
L_TOOL = 130.0              # wrist axis -> grasp centre
L_FLANGE = 32.0             # wrist axis -> tool-interface face
BASE_PLATE = (180.0, 180.0, 6.35) # 1/4 in aluminium
SERVO = (45.2, 24.7, 35.0)  # STS3215 and STS3250 share this envelope
R_TARGET = 300.0            # required horizontal reach to grasp centre
PART = (30.0, 30.0, 40.0)   # representative aluminium part, 97 g at 2700 kg/m3
Z_GRASP = 25.0              # grasp centre above table
Z_LIFT = 100.0              # straight lift

# ---- joint limits (deg), software limits; hard stops 5 deg outside
LIMITS = {"q1": (-150, 150), "q2": (-5, 115), "q3": (-140, 0), "q4": (-110, 60)}

# ---- point masses: name, grams, +/- grams, carried by, distance along that member (mm), basis
MASSES = [
    ("Upper-arm link (printed)",        75, 25, "upper", 82,  "estimate"),
    ("Elbow servo STS3215",             55,  2, "upper", 150, "assumed, weigh one"),
    ("Elbow bearing, screws",           20,  8, "upper", 165, "estimate"),
    ("Cables along arm",                25, 10, "upper", 165, "estimate, lumped at elbow"),
    ("Forearm link (printed)",          50, 18, "fore",  82,  "estimate"),
    ("Wrist servo STS3215",             55,  2, "fore",  150, "assumed, weigh one"),
    ("Wrist bracket, bearing",          15,  6, "fore",  165, "estimate"),
    ("Tool interface plates",           25,  8, "tool",  30,  "estimate"),
    ("Gripper servo STS3215",           55,  2, "tool",  55,  "assumed, weigh one"),
    ("Gripper body and jaws (printed)", 45, 15, "tool",  80,  "estimate"),
    ("Object",                         100, 10, "tool",  130, "requirement"),
]
ROLL_MODULE = ("Roll module (servo + bracket)", 75, 12, "tool", 40, "estimate")

# ---- manufacturer ratings at 12 V (sources in docs/design.md); duty cycle for "rated" is NOT documented
RATED = {"STS3215": 10 * KGCM, "STS3250": 16 * KGCM}
STALL = {"STS3215": 30 * KGCM, "STS3250": 50 * KGCM}
JOINT_SERVO = {"q1": "STS3215", "q2": "STS3250", "q3": "STS3215", "q4": "STS3215", "grip": "STS3215"}
ALPHA = 5.0                 # rad/s^2, planned peak joint acceleration (dynamic allowance)
BACKLASH_DEG = 0.5          # STS3215 documented maximum; assumed for STS3250
COUNT_DEG = 360 / 4096

"""Franka Emika Panda description backed by the official MuJoCo Menagerie model.

The MJCF lives unmodified in robots/models/franka_emika_panda (see SOURCE.txt).
Arm actuators 1-7 are Menagerie position servos: ctrl is a joint-angle setpoint
and MuJoCo computes the torque tau = kp * (ctrl - q) - kd * qdot, clipped to
the actuator force range. Actuator 8 drives the gripper (0 = closed, 255 = open).
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "franka_emika_panda"
MODEL_XML = MODEL_DIR / "panda.xml"

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 8))
ARM_ACTUATORS = tuple(f"actuator{i}" for i in range(1, 8))
GRIPPER_ACTUATOR = "actuator8"
GRIPPER_OPEN = 255.0
BASE_BODY = "link0"
EE_BODY = "hand"
EE_SITE = "ee_site"
# Point midway between the fingertips, measured from the hand body origin.
EE_SITE_OFFSET = (0.0, 0.0, 0.1034)

# Menagerie "home" keyframe for the arm joints.
HOME_QPOS = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# Maximum joint speeds (rad/s) from the Franka Emika Panda datasheet. The
# Menagerie MJCF does not model them; the MPC uses them as constraints and the
# benchmark reports violations.
VELOCITY_LIMITS = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])


@dataclass(frozen=True)
class Panda:
    """Name-level description of the Panda used by the engine and controllers."""

    arm_joints: tuple[str, ...] = ARM_JOINTS
    arm_actuators: tuple[str, ...] = ARM_ACTUATORS
    gripper_actuator: str = GRIPPER_ACTUATOR
    base_body: str = BASE_BODY
    ee_site: str = EE_SITE
    home_qpos: tuple[float, ...] = tuple(HOME_QPOS)
    velocity_limits: tuple[float, ...] = tuple(VELOCITY_LIMITS)

    @property
    def dof(self) -> int:
        return len(self.arm_joints)

    def load_spec(self) -> mujoco.MjSpec:
        """Load the Menagerie MJCF as an editable spec and add an end-effector site."""
        if not MODEL_XML.is_file():
            raise FileNotFoundError(f"Panda model not found at {MODEL_XML}")
        spec = mujoco.MjSpec.from_file(str(MODEL_XML))
        spec.body(EE_BODY).add_site(
            name=self.ee_site,
            pos=EE_SITE_OFFSET,
            size=[0.005, 0, 0],
            rgba=[0, 1, 0, 0.5],
            group=4,
        )
        return spec

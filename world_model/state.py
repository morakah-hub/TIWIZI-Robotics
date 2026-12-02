"""State and action layout of the learned model, and conversion from/to MuJoCo.

State (33 numbers), measured after a physics step:
    q (7)      arm joint angles, rad          qd (7)   arm joint velocities, rad/s
    fq (2)     finger joint positions, m      fqd (2)  finger joint velocities, m/s
    bp (3)     box position (world), m        br (6)   box rotation: first two columns of its matrix
    bv (6)     box free-joint velocity (MuJoCo qvel: linear world frame, angular body frame)
Action (8 numbers), held for one 20 ms model step:
    7 arm torques / torque limit (in [-1, 1]), gripper command / 255 (0 = closed, 1 = open)

The end-effector pose is not part of the state: it follows exactly from q by forward kinematics.
"""

from __future__ import annotations

import mujoco
import numpy as np

STATE_DIM, ACTION_DIM = 33, 8
Q, QD, FQ, FQD = slice(0, 7), slice(7, 14), slice(14, 16), slice(16, 18)
BP, BR, BV = slice(18, 21), slice(21, 27), slice(27, 33)
ARM = slice(0, 18)
STATE_NAMES = ([f"q{i + 1}" for i in range(7)] + [f"qd{i + 1}" for i in range(7)] + ["fq1", "fq2", "fqd1", "fqd2"]
               + ["box_x", "box_y", "box_z"] + [f"box_r{i}" for i in range(6)]
               + ["box_vx", "box_vy", "box_vz", "box_wx", "box_wy", "box_wz"])
GRIPPER_SCALE = 255.0


def rot6_from_matrix(R: np.ndarray) -> np.ndarray:
    """First two columns of a rotation matrix (..., 3, 3) -> (..., 6)."""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def matrix_from_rot6(r6: np.ndarray) -> np.ndarray:
    """Gram-Schmidt: (..., 6) -> rotation matrices (..., 3, 3)."""
    a, b = r6[..., :3], r6[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def quat_from_matrix(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).reshape(9))
    return q


class StateIO:
    """Index bookkeeping for one compiled scene (Panda + free box named by `object_joint`)."""

    def __init__(self, model: mujoco.MjModel, arm_joints, object_joint: str = "object_free",
                 finger_joints=("finger_joint1", "finger_joint2")):
        self.model = model
        jq = lambda name: int(model.jnt_qposadr[model.joint(name).id])  # noqa: E731
        jv = lambda name: int(model.jnt_dofadr[model.joint(name).id])  # noqa: E731
        self.arm_q = np.array([jq(j) for j in arm_joints])
        self.arm_v = np.array([jv(j) for j in arm_joints])
        self.fin_q = np.array([jq(j) for j in finger_joints])
        self.fin_v = np.array([jv(j) for j in finger_joints])
        self.obj_q = jq(object_joint)
        self.obj_v = jv(object_joint)

    @classmethod
    def from_engine(cls, engine) -> "StateIO":
        return cls(engine.model, engine.robot.arm_joints)

    def pack(self, data: mujoco.MjData) -> np.ndarray:
        s = np.empty(STATE_DIM)
        s[Q], s[QD] = data.qpos[self.arm_q], data.qvel[self.arm_v]
        s[FQ], s[FQD] = data.qpos[self.fin_q], data.qvel[self.fin_v]
        s[BP] = data.qpos[self.obj_q:self.obj_q + 3]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, data.qpos[self.obj_q + 3:self.obj_q + 7])
        s[BR] = rot6_from_matrix(R.reshape(3, 3))
        s[BV] = data.qvel[self.obj_v:self.obj_v + 6]
        return s

    def write_qpos(self, state: np.ndarray, qpos: np.ndarray) -> np.ndarray:
        """qpos for rendering a (predicted) state in a render-only MjData. Never used on the plant."""
        qpos = qpos.copy()
        qpos[self.arm_q], qpos[self.fin_q] = state[Q], state[FQ]
        qpos[self.obj_q:self.obj_q + 3] = state[BP]
        qpos[self.obj_q + 3:self.obj_q + 7] = quat_from_matrix(matrix_from_rot6(state[BR]))
        return qpos


def normalize_action(tau: np.ndarray, tau_limits: np.ndarray, gripper_ctrl: float) -> np.ndarray:
    return np.concatenate([np.asarray(tau, float) / tau_limits, [gripper_ctrl / GRIPPER_SCALE]])


def torque_from_action(action: np.ndarray, tau_limits: np.ndarray) -> tuple[np.ndarray, float]:
    return np.asarray(action[:7]) * tau_limits, float(action[7]) * GRIPPER_SCALE

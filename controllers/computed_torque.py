"""Computed-torque control (inverse dynamics + PD) for torque-actuated arms.

    qdd_des = qdd_ref + Kp (q_ref - q) + Kd (qd_ref - qd)
    tau     = InverseDynamics(q, qd, qdd_des)          (MuJoCo mj_inverse)
    tau     = clip(tau, torque limits)

With an exact model the closed-loop error obeys e'' + Kd e' + Kp e = 0, so
Kp = wn^2 and Kd = 2 zeta wn set the error dynamics directly. It runs every
physics step (500 Hz) and is the torque-level baseline for the torque MPC (and
the MPC's fallback). It uses the same MuJoCo model as the simulation, so it has
perfect model knowledge; it ignores velocity and joint-position limits.
"""

import numpy as np

from controllers.base import Controller
from controllers.dynamics import ArmInverseDynamics


class ComputedTorqueController(Controller):
    def __init__(
        self,
        dynamics: ArmInverseDynamics,
        torque_limits: np.ndarray,
        natural_frequency: float | np.ndarray = 25.0,
        damping_ratio: float | np.ndarray = 1.0,
    ):
        self.dynamics = dynamics
        self.torque_limits = np.asarray(torque_limits, dtype=float)
        dof = len(self.torque_limits)
        wn = np.broadcast_to(np.asarray(natural_frequency, dtype=float), (dof,))
        zeta = np.broadcast_to(np.asarray(damping_ratio, dtype=float), (dof,))
        self.kp = wn**2
        self.kd = 2 * zeta * wn

    def reset(self) -> None:
        pass

    def compute(self, q, qd, q_ref, qd_ref, dt, t=None, qdd_ref=None):
        qdd_ff = np.zeros_like(q) if qdd_ref is None else qdd_ref
        qdd_des = qdd_ff + self.kp * (q_ref - q) + self.kd * (qd_ref - qd)
        tau = self.dynamics.torque(q, qd, qdd_des)
        return np.clip(tau, self.torque_limits[:, 0], self.torque_limits[:, 1])

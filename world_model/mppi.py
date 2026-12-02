"""MPPI (model-predictive path integral) control that plans with the learned dynamics model.

Every 20 ms: sample `samples` torque sequences around the previous plan, imagine each one `horizon`
steps ahead with the learned ensemble (each sample on one member), score them with the torque MPC's
tracking objective (joint position and velocity error against the same reference preview, effort,
smoothness), average them with weights exp(-cost / lambda), apply the first torque and hold it for the
20 ms step. No MuJoCo model is used for planning.

Measurements: the arm state (q, qd) comes from compute(); finger positions and the box pose come from
an observer callable (known world, as in v0.6). In scenes without the box, a box resting on the table
is assumed (in the training distribution, and far from the arm).

Offset-free option (`bias_filter` > 0), the learned-model analogue of the v0.4 disturbance observer: after
each 20 ms step the measured arm state is compared with the model's prediction for the action that was
applied; the filtered difference (joint positions and velocities only) is added to every imagined step.

At the first update the plan is initialized with the learned model's own holding torque (found by
gradient descent on the model: the torque for which it predicts no motion), then refined with extra
MPPI iterations.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from controllers.base import Controller
from world_model.model import WorldModel, pick_device
from world_model.state import ACTION_DIM, BR, FQ, FQD, Q, QD, STATE_DIM, StateIO, rot6_from_matrix

# Box resting on the table, away from the arm (used when the scene has no box).
NOMINAL_BOX = {"pos": [0.5, 0.2, 0.43]}


class LearnedMPPIController(Controller):
    def __init__(self, model: WorldModel, tau_limits, control_period: float = 0.02, physics_dt: float = 0.002,
                 samples: int = 256, horizon: int = 25, noise_fraction: float = 0.06, temperature: float = 1.0,
                 iterations: int = 1, warmup_iterations: int = 8, weights: dict | None = None,
                 reference_preview=None, observer=None, gripper: float = 1.0, seed: int = 0,
                 bias_filter: float = 0.0):
        self.model = model
        self.device = next(model.parameters()).device
        self.tau_lim = np.asarray(tau_limits, float)
        self.substeps = int(round(control_period / physics_dt))
        self.Ts = control_period
        self.K = samples - samples % model.members
        self.H, self.sigma, self.temperature = horizon, noise_fraction, temperature
        self.iterations, self.warmup = iterations, warmup_iterations
        w = {"position": 1.0e4, "velocity": 1.0e2, "effort": 1.0, "smooth": 10.0, **(weights or {})}
        self.w = {k: float(v) for k, v in w.items()}
        self.reference_preview, self.observer, self.gripper = reference_preview, observer, gripper
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.bias_filter = float(bias_filter)
        self._arm = torch.zeros(STATE_DIM, dtype=torch.bool, device=self.device)
        self._arm[Q], self._arm[QD] = True, True
        self.reset()

    def reset(self) -> None:
        self._step, self._plan, self._command, self._last = 0, None, np.zeros(7), None
        self._bias, self._predicted = None, None
        self.update_times: list[float] = []
        self.using_fallback = False

    # ------------------------------------------------------------------ state
    def _full_state(self, q, qd) -> np.ndarray:
        if self.observer is not None:
            s = np.asarray(self.observer(), float).copy()
        else:
            s = np.zeros(STATE_DIM)
            s[FQ] = 0.04
            s[18:21] = NOMINAL_BOX["pos"]
            s[BR] = rot6_from_matrix(np.eye(3))
        s[Q], s[QD] = q, qd
        s[FQD] = 0.0 if self.observer is None else s[FQD]
        return s

    def _references(self, t, q_ref, qd_ref) -> tuple[torch.Tensor, torch.Tensor]:
        rq, rqd = [], []
        for k in range(1, self.H + 1):
            if self.reference_preview is not None:
                a, b = self.reference_preview(t + k * self.Ts)
            else:
                a, b = np.asarray(q_ref) + np.asarray(qd_ref) * k * self.Ts, np.asarray(qd_ref)
            rq.append(a)
            rqd.append(b)
        f = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=self.device)  # noqa: E731
        return f(rq), f(rqd)

    # ------------------------------------------------------------------ planning
    def holding_torque(self, x0: torch.Tensor, steps: int = 150) -> torch.Tensor:
        """Normalized torque for which the learned model predicts zero joint acceleration at x0."""
        u = torch.zeros(7, device=self.device, requires_grad=True)
        opt = torch.optim.Adam([u], lr=0.02)
        g = torch.tensor([self.gripper], device=self.device)
        s = x0.expand(self.model.members, 1, -1)
        for _ in range(steps):
            a = torch.cat([u, g]).expand(self.model.members, 1, -1)
            nxt = self.model.step(s, a)
            loss = ((nxt[..., QD] - s[..., QD]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                u.clamp_(-1, 1)
        return u.detach()

    @torch.no_grad()
    def _iterate(self, x0, plan, rq, rqd) -> tuple[torch.Tensor, float]:
        E, K, H = self.model.members, self.K, self.H
        eps = torch.randn((K, H, 7), generator=self.gen, device=self.device) * self.sigma
        U = (plan.unsqueeze(0) + eps).clamp(-1, 1)
        U[0] = plan  # keep the current plan as one sample
        g = torch.full((K, H, 1), self.gripper, device=self.device)
        A = torch.cat([U, g], dim=-1).view(E, K // E, H, ACTION_DIM)
        s = x0.expand(E, K // E, -1)
        cost = torch.zeros(E, K // E, device=self.device)
        for k in range(H):
            s = self.model.step(s, A[:, :, k])
            if self._bias is not None:
                s = s + self._bias
            cost += self.w["position"] * ((s[..., Q] - rq[k]) ** 2).sum(-1)
            cost += self.w["velocity"] * ((s[..., QD] - rqd[k]) ** 2).sum(-1)
        cost = cost.view(K)
        cost += self.w["effort"] * (U ** 2).sum((1, 2))
        cost += self.w["smooth"] * ((U[:, 1:] - U[:, :-1]) ** 2).sum((1, 2))
        if self._last is not None:
            cost += self.w["smooth"] * ((U[:, 0] - self._last) ** 2).sum(-1)
        cost = torch.nan_to_num(cost, nan=1e12, posinf=1e12)
        c = cost - cost.min()
        lam = self.temperature * c.mean().clamp_min(1e-9)
        wts = torch.softmax(-c / lam, dim=0)
        return (wts[:, None, None] * U).sum(0), float(cost.min())

    def _update(self, q, qd, q_ref, qd_ref, t) -> None:
        start = time.perf_counter()
        x0 = torch.as_tensor(self._full_state(q, qd), dtype=torch.float32, device=self.device)
        rq, rqd = self._references(t, q_ref, qd_ref)
        if self.bias_filter > 0:
            if self._bias is None:
                self._bias = torch.zeros(STATE_DIM, device=self.device)
            if self._predicted is not None:  # prediction error of the last step, arm entries only
                err = torch.where(self._arm, x0 - self._predicted, torch.zeros_like(x0))
                self._bias = self._bias + self.bias_filter * (err - self._bias)
        iters = self.iterations
        if self._plan is None:
            hold = self.holding_torque(x0)
            self._plan = hold.expand(self.H, 7).clone()
            self._last = None
            iters += self.warmup
        else:
            self._plan = torch.cat([self._plan[1:], self._plan[-1:]], dim=0)
        for _ in range(iters):
            self._plan, self.last_cost = self._iterate(x0, self._plan, rq, rqd)
        self._last = self._plan[0].clone()
        self._command = self._plan[0].cpu().numpy() * self.tau_lim
        if self.bias_filter > 0:  # what the model (with the current bias) expects this command to do
            with torch.no_grad():
                a = torch.cat([self._plan[0], torch.tensor([self.gripper], device=self.device)])
                nxt = self.model.step(x0.expand(self.model.members, 1, -1), a.expand(self.model.members, 1, -1)).mean(0)[0]
                self._predicted = nxt + self._bias
        self.update_times.append(time.perf_counter() - start)

    def compute(self, q, qd, q_ref, qd_ref, dt, t=None, qdd_ref=None):
        t = self._step * dt if t is None else t
        if self._step % self.substeps == 0:
            self._update(np.asarray(q, float), np.asarray(qd, float), q_ref, qd_ref, t)
        self._step += 1
        return np.clip(self._command, -self.tau_lim, self.tau_lim)

    def stats(self) -> dict:
        ut = np.array(self.update_times) * 1e3
        return {"updates": len(ut), "update_ms_mean": float(ut.mean()) if len(ut) else None,
                "update_ms_p95": float(np.percentile(ut, 95)) if len(ut) else None,
                "update_ms_max": float(ut.max()) if len(ut) else None}


def build_learned_mppi(ctrl_cfg: dict, engine, reference_preview=None) -> LearnedMPPIController:
    """Controller type `learned_mppi` (simulation/runner.py). Settings: ctrl_cfg["learned_mppi"]."""
    cfg = dict(ctrl_cfg.get("learned_mppi") or {})
    root = Path(__file__).resolve().parent.parent
    path = Path(cfg.pop("model"))
    model = WorldModel.load(path if path.is_absolute() else root / path, pick_device(cfg.pop("device", "cpu")))
    try:
        io = StateIO.from_engine(engine)
        observer = lambda: io.pack(engine.data)  # noqa: E731  (finger encoders + known box pose)
    except (KeyError, ValueError):  # no box in this scene: nominal resting box
        observer = None
    tau = np.abs(engine.model.actuator_forcerange[engine.arm_actuator_ids]).max(axis=1)
    return LearnedMPPIController(model, tau, physics_dt=engine.dt, reference_preview=reference_preview,
                                 observer=observer, **cfg)

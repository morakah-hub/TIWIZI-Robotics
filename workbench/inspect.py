"""Inspectors, explanations and plots data for the workbench (v0.7). Reads `Recording`s only."""

from __future__ import annotations

import numpy as np

from workbench.api import RequestError
from workbench.runs import Recording

PLOT_FIELDS = ("q", "q_ref", "qd", "qd_ref", "tau", "d_hat", "mpc_cmd", "feedthrough")


def _down(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


def telemetry(rec: Recording | None, max_points: int = 1500) -> dict:
    """Time series for the plots, downsampled to at most max_points (uniform in sample index)."""
    if rec is None or not len(rec.t):
        return {"available": False}
    d = rec.data
    idx = _down(len(rec.t), max_points)
    ee_err = 1e3 * np.linalg.norm(d["ee"][idx] - d["ee_ref"][idx], axis=1)
    phases = d["phase"][idx].tolist()
    out = {"available": True, "run_id": rec.meta["run_id"], "t": d["t"][idx], "ee_err_mm": ee_err,
           "phase": phases, "fallback": d["fallback"][idx], "force_n": np.linalg.norm(d["force"][idx], axis=1),
           "obj_z": d["obj_pos"][idx, 2], "grip_mm": 1e3 * d["grip_width"][idx], "forbidden": d["forbidden"][idx],
           "clearance_mm": d["clearance"][idx], "sample_dt": rec.meta["sample_dt"],
           "events": rec.events, "result": rec.result, "kind": rec.meta["kind"],
           "summary": rec.meta["resolved_summary"]}
    for f in PLOT_FIELDS:
        out[f] = d[f][idx]
    return out


def inspect(rec: Recording | None, kind: str, t, params: dict) -> dict:
    raise RequestError("inspectors are not implemented yet")


def explain(rec: Recording | None, t) -> dict:
    raise RequestError("explanations are not implemented yet")


def sandbox(params: dict) -> dict:
    raise RequestError("the sandbox is not implemented yet")

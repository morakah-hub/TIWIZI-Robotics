"""Smoke tests for standalone tools: the MuJoCo box-box reproduction and the GPU check."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import repro_box_box_margin as repro  # noqa: E402


@pytest.mark.parametrize("name,size,q", repro.FIXED_POSES)
def test_repro_fixed_poses_are_inside_the_margin_and_missed(name, size, q):
    m, d = repro.build(size)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    gap = mujoco.mj_geomDistance(m, d, 0, 1, 0.5, None)
    assert 0.001 < gap < 0.003, name
    # Pins the upstream behavior (MuJoCo 3.16 and 4.0.1). If this fails after an upgrade, the bug may
    # be fixed: re-run tools/repro_box_box_margin.py and tools/audit_clearance.py.
    assert repro.contacts(m, d) == [], name


def test_repro_interior_poses_get_exact_margin_contacts():
    missed, errs = repro.sweep(np.random.default_rng(1), 100, "interior")
    assert missed == 0 and np.abs(errs).max() < 1e-6


def test_check_gpu_runs_on_cpu(capsys):
    pytest.importorskip("torch")
    from tools import check_gpu
    assert check_gpu.main() == 0
    out = capsys.readouterr().out
    assert "CUDA available:" in out and "cpu" in out

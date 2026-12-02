"""v0.9 learned dynamics model: data integrity, state layout, model, training, planning, wiring.

Uses tests/data/wm_sample.npz (a few explore and pick-and-place episodes from world_model.collect) and
tiny models trained here, so the tests run in seconds and need no checkpoint from datasets/.
"""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from world_model import collect as C  # noqa: E402
from world_model.model import WorldModel, orthonormalize_rot6  # noqa: E402
from world_model.state import (BP, BR, Q, QD, STATE_DIM, StateIO, matrix_from_rot6, rot6_from_matrix,  # noqa: E402
                               torque_from_action)

SAMPLE = Path(__file__).resolve().parent / "data" / "wm_sample.npz"


@pytest.fixture(scope="module")
def wm():
    return C.load_wm_config()


@pytest.fixture(scope="module")
def sample():
    return C.load_dataset(SAMPLE)


def replay(wm, ep) -> np.ndarray:
    """Re-run an episode's logged actions open loop in a fresh plant; return the visited states."""
    e = C.make_plant(wm["base"], ep["case"])
    e.reset(np.asarray(wm["base"]["pick_place"]["start"], float))
    e.set_gripper(float(wm["base"]["pick_place"]["gripper"]["open"]))
    io, n = StateIO.from_engine(e), C.physics_substeps(wm)
    lim = np.abs(e.model.actuator_forcerange[e.arm_actuator_ids]).max(axis=1)
    out = [io.pack(e.data)]
    for a in ep["actions"]:
        tau, grip = torque_from_action(a, lim)
        e.set_arm_command(tau)
        e.set_gripper(grip)
        e.step(n)
        out.append(io.pack(e.data))
    return np.array(out)


# --- data ------------------------------------------------------------------------------


def test_sample_has_both_episode_kinds_and_consistent_shapes(sample):
    kinds = {ep["kind"] for ep in sample["episodes"]}
    assert kinds == {"explore", "pick_place"}
    for ep in sample["episodes"]:
        assert ep["states"].shape == (len(ep["actions"]) + 1, STATE_DIM)
        assert np.all(np.abs(ep["actions"][:, :7]) <= 1.0 + 1e-6)
        assert np.all((ep["actions"][:, 7] >= 0) & (ep["actions"][:, 7] <= 1))
        assert np.all(np.isfinite(ep["states"]))


def test_logged_actions_reproduce_an_explore_episode(wm):
    """The logged action is exactly what the motors applied: replaying it reproduces the states."""
    wm = {**wm, "collect": {**wm["collect"], "explore": {**wm["collect"]["explore"], "duration": 1.0}}}
    ep = C.run_explore(wm, seed=3)
    assert len(ep["actions"]) == 50
    states = replay(wm, ep)
    arm = np.r_[Q, QD]
    np.testing.assert_allclose(states[:, arm], ep["states"][:, arm], atol=1e-6)
    # tau / limit * limit is not bit-exact (~1e-16 relative); the stiff gripper amplifies that to ~4e-5 in
    # finger speed after it closes (measured), so the fingers get a looser bound.
    np.testing.assert_allclose(states, ep["states"], atol=1e-4)


def test_logged_actions_reproduce_a_pick_place_episode(wm, sample):
    """Also for supervisor episodes: torque held 20 ms by the wrapper, gripper latched at step boundaries.
    float32 storage limits the agreement; contact makes errors grow, so only the first 2 s are compared."""
    ep = next(e for e in sample["episodes"] if e["kind"] == "pick_place")
    ep = {**ep, "actions": ep["actions"][:100]}
    states = replay(wm, ep)
    np.testing.assert_allclose(states[:, Q], ep["states"][:101, Q], atol=1e-4)


def test_pick_place_sample_episode_lifted_the_box(sample):
    ep = next(e for e in sample["episodes"] if e["kind"] == "pick_place" and e["success"])
    z = ep["states"][:, BP][:, 2]
    assert z.max() - z[0] > 0.05  # the box really was carried (>= 50 mm lift, v0.6 criterion)


# --- state layout ------------------------------------------------------------------------


def test_rot6_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
        R = R.reshape(3, 3)
        np.testing.assert_allclose(matrix_from_rot6(rot6_from_matrix(R)), R, atol=1e-12)
        noisy = rot6_from_matrix(R) + rng.normal(0, 1e-3, 6)
        Rn = matrix_from_rot6(noisy)
        np.testing.assert_allclose(Rn @ Rn.T, np.eye(3), atol=1e-12)
    t = torch.as_tensor(rot6_from_matrix(R) * 3.0)
    np.testing.assert_allclose(orthonormalize_rot6(t).numpy(), rot6_from_matrix(R), atol=1e-9)


def test_pack_and_write_qpos_round_trip(wm, sample):
    ep = sample["episodes"][-1]
    e = C.make_plant(wm["base"], ep["case"])
    io = StateIO.from_engine(e)
    d = mujoco.MjData(e.model)
    for s in ep["states"][::50]:
        d.qpos[:] = io.write_qpos(s.astype(float), e.data.qpos)
        d.qvel[:] = 0.0
        got = io.pack(d)
        np.testing.assert_allclose(got[:QD.start], s[:QD.start], atol=1e-6)
        np.testing.assert_allclose(got[BP], s[BP], atol=1e-6)
        np.testing.assert_allclose(got[BR], s[BR], atol=1e-5)


# --- model and training ------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_model(wm, tmp_path_factory):
    from world_model.train import train
    w = {**wm, "model": {"ensemble": 3, "hidden": 64, "layers": 2},
         "train": {**wm["train"], "batch_size": 256, "output_dir": str(tmp_path_factory.mktemp("ckpt"))}}
    path = train(w, SAMPLE, "cpu", 6, 3, "tiny", log=lambda *_: None)
    return path


def test_training_reduces_the_loss_and_saves_the_split(tiny_model):
    m = WorldModel.load(tiny_model)
    hist = m.extra["history"]
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert m.extra["multistep"] == 3 and len(m.extra["held_out_episodes"]) >= 2


def test_model_step_shapes_and_orthonormal_box_rotation(tiny_model, sample):
    m = WorldModel.load(tiny_model)
    ep = sample["episodes"][0]
    s0 = torch.as_tensor(ep["states"][:4])
    acts = torch.as_tensor(np.stack([ep["actions"][i:i + 5] for i in range(4)]))
    r = m.rollout(s0, acts)
    assert r.shape == (m.members, 4, 6, STATE_DIM)
    np.testing.assert_allclose(r[:, :, 0].numpy(), np.broadcast_to(ep["states"][:4], (m.members, 4, STATE_DIM)))
    R = matrix_from_rot6(r[..., BR].numpy().astype(float))
    np.testing.assert_allclose(R @ np.swapaxes(R, -1, -2), np.broadcast_to(np.eye(3), R.shape), atol=1e-5)


def test_save_load_round_trip(tiny_model, tmp_path):
    m = WorldModel.load(tiny_model)
    m.save(tmp_path / "m.pt", m.extra)
    m2 = WorldModel.load(tmp_path / "m.pt")
    x, a = torch.randn(m.members, 2, STATE_DIM), torch.randn(m.members, 2, 8)
    assert torch.equal(m.step(x, a), m2.step(x, a))


def test_evaluation_reports_errors_in_physical_units(tiny_model, wm, tmp_path):
    from world_model.evaluate import evaluate
    out = evaluate(tiny_model, wm, "cpu", tmp_path)
    assert (tmp_path / "eval.json").exists() and (tmp_path / "horizon.png").exists()
    assert out["horizon_steps"] == 150
    row = out["table"]["all"]
    assert row["0.02 s"]["end effector (mm)"][0] <= row["3 s"]["end effector (mm)"][0]


# --- planning ----------------------------------------------------------------------------


def test_mppi_returns_finite_torques_within_limits(tiny_model, sample):
    from world_model.mppi import LearnedMPPIController
    m = WorldModel.load(tiny_model)
    lim = np.array([87.0] * 4 + [12.0] * 3)
    s = sample["episodes"][0]["states"][10].astype(float)
    c = LearnedMPPIController(m, lim, samples=30, horizon=5, warmup_iterations=1, observer=lambda: s)
    for k in range(20):
        tau = c.compute(s[Q], s[QD], s[Q], np.zeros(7), 0.002, t=k * 0.002)
        assert np.all(np.isfinite(tau)) and np.all(np.abs(tau) <= lim + 1e-9)
    assert c.stats()["updates"] == 2  # one update per 20 ms (10 physics steps)


def test_mppi_bias_is_the_filtered_prediction_error_on_arm_entries(tiny_model, sample):
    """bias_filter: after a step, bias += alpha * (measured - predicted), arm q/qd entries only."""
    from world_model.mppi import LearnedMPPIController
    m = WorldModel.load(tiny_model)
    lim = np.array([87.0] * 4 + [12.0] * 3)
    s = sample["episodes"][0]["states"][10].astype(float)
    c = LearnedMPPIController(m, lim, samples=10, horizon=3, warmup_iterations=0, observer=lambda: s, bias_filter=0.5)
    c.compute(s[Q], s[QD], s[Q], np.zeros(7), 0.002, t=0.0)
    assert torch.count_nonzero(c._bias) == 0
    predicted = c._predicted.clone()
    for k in range(1, 11):
        c.compute(s[Q], s[QD], s[Q], np.zeros(7), 0.002, t=k * 0.002)
    err = torch.as_tensor(s, dtype=torch.float32) - predicted
    expected = torch.zeros_like(err)
    expected[Q], expected[QD] = 0.5 * err[Q], 0.5 * err[QD]
    torch.testing.assert_close(c._bias, expected, atol=1e-5, rtol=1e-4)


def test_compare_uses_the_training_plant(wm, tiny_model):
    from world_model.compare import make_config
    from simulation.runner import SimulationRunner
    cfg = make_config("torque_ctc", [{"name": "t", "position": [0.5, 0.0, 0.7]}], wm, tiny_model)
    r = SimulationRunner(cfg)
    assert r.engine.model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert r.engine.model.opt.impratio == pytest.approx(float(wm["base"]["physics"]["impratio"]))


def test_learned_mppi_is_a_runner_controller(tiny_model, wm):
    from world_model.compare import make_config
    from simulation.runner import SimulationRunner
    cfg = make_config("learned_mppi", [{"name": "t", "position": [0.5, 0.0, 0.7]}], wm, tiny_model)
    cfg["controller"]["learned_mppi"].update(samples=20, horizon=3, warmup_iterations=0)
    r = SimulationRunner(cfg)
    assert r.engine.robot.actuation == "torque"
    for _ in range(25):
        r.step()
    assert np.all(np.isfinite(r.engine.arm_qpos()))

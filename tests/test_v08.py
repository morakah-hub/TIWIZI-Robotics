"""v0.8: persistent goal-conditioned recovery (milestone 1) and slide-skill discovery (milestone 2).

Headless. The integration tests run short real episodes (a few seconds of wall time each).
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

import recovery
from simulation.persistent import (Coworker, GoalAwarePolicy, Observation, OnePassPolicy, OrderBook,
                                   RepeatOnChangePolicy, WorkOrder)
from simulation.runner import load_config
from simulation.skills import Setup, SkillEpisode, load_recipe, rollout, save_recipe

ROOT = Path(__file__).resolve().parent.parent
Z = 0.43  # box center height on the table


def obs(x, y, tilt=0.0, t=5.0):
    return Observation(t, np.array([x, y, Z]), 0.0, tilt, True, True)


# ---------------------------------------------------------------------------------------------- milestone 1: logic


def test_order_book_returns_the_latest_issued_order():
    book = OrderBook([WorkOrder("A", (0.5, -0.2), 0.01, 10.0, 2.0)])
    assert book.current(1.0) is None and book.current(2.0).label == "A"
    book.issue(WorkOrder("B", (0.5, -0.05), 0.01, 10.0, 7.0))
    assert book.current(6.9).label == "A" and book.current(7.0).label == "B"


def test_goal_aware_leaves_a_satisfied_order_and_repairs_a_violated_one():
    order = WorkOrder("A", (0.5, -0.2), 0.01, 10.0)
    p = GoalAwarePolicy(Z)
    assert p.decide(obs(0.5, -0.195), order).kind == "leave"          # 5 mm: inside the tolerance
    d = p.decide(obs(0.5, -0.17), order)                               # 30 mm: outside
    assert d.kind == "pick_place" and d.target == (0.5, -0.2)
    assert p.decide(obs(0.5, -0.2, tilt=30.0), order).kind == "pick_place"  # tipped over


def test_goal_aware_accepts_a_part_that_satisfies_a_revised_order():
    p = GoalAwarePolicy(Z)
    assert p.decide(obs(0.5, -0.05), WorkOrder("B", (0.5, -0.05), 0.01, 10.0)).kind == "leave"
    assert p.decide(obs(0.5, -0.05), WorkOrder("A", (0.5, -0.2), 0.01, 10.0)).kind == "pick_place"


def test_repeat_on_change_ignores_the_order_and_reacts_to_any_motion():
    p = RepeatOnChangePolicy(Z, {"change_threshold": 0.002})
    first = p.decide(obs(0.5, 0.2), WorkOrder("A", (0.5, -0.2), 0.01, 10.0))
    assert first.kind == "pick_place"
    p.job_finished(first, True, None)
    assert p.decide(obs(0.5, -0.2), WorkOrder("A", (0.5, -0.2), 0.01, 10.0)).kind == "wait"  # reference taken
    moved = p.decide(obs(0.5, -0.196), WorkOrder("A", (0.5, -0.2), 0.01, 10.0))               # 4 mm: still valid
    assert moved.kind == "pick_place" and moved.target == (0.5, -0.2)


def test_one_pass_acts_once():
    p = OnePassPolicy(Z)
    d = p.decide(obs(0.5, 0.2), WorkOrder("A", (0.5, -0.2), 0.01, 10.0))
    p.job_finished(d, True, None)
    assert p.decide(obs(0.4, 0.0), WorkOrder("A", (0.5, -0.2), 0.01, 10.0)).kind == "wait"


@pytest.mark.parametrize("before,after,effect", [
    ({"satisfied": True}, {"satisfied": False}, "harmful"),
    ({"satisfied": False}, {"satisfied": True}, "helpful"),
    ({"satisfied": True}, {"satisfied": True}, "acceptable"),
    ({"satisfied": False}, {"satisfied": False}, "neutral_unsatisfied"),
])
def test_coworker_effect_classification(before, after, effect):
    assert Coworker._classify(before, after) == effect


# ---------------------------------------------------------------------------------------------- milestone 1: episodes


@pytest.fixture(scope="module")
def rec_cfg():
    return load_config(recovery.CONFIG)


def _run(cfg, case_id, method):
    specs = {s["id"]: s for s in recovery.case_list(cfg)}
    return recovery.run(cfg, specs[case_id], method)


def test_goal_aware_repairs_a_harmful_push_from_the_current_state(rec_cfg):
    r = _run(rec_cfg, "L1:harmful", "goal_aware")
    cw = r["coworker"][0]
    assert cw["effect"] == "harmful" and cw["displacement_mm"] > 20 and cw["arm_object_clearance_mm"] > 50
    assert r["stable_goal_completion"] and r["final_distance_mm"] < 10
    assert r["pick_attempts"] == 2 and r["unnecessary_pick_attempts"] == 0 and r["forbidden_contact_steps"] == 0
    assert r["jobs"][1]["object_start"] == pytest.approx(cw["object_settled"], abs=2e-3)  # repair from where it lay


def test_goal_aware_leaves_an_acceptable_displacement_alone(rec_cfg):
    r = _run(rec_cfg, "L1:acceptable", "goal_aware")
    assert r["coworker"][0]["effect"] == "acceptable" and 0 < r["coworker"][0]["displacement_mm"] < 10
    assert r["stable_goal_completion"] and r["pick_attempts"] == 1 and r["forbidden_contact_steps"] == 0
    assert any(d["decision"] == "leave" and d["t"] > r["coworker"][0]["t_start"] for d in r["decisions"])


def test_order_a_and_order_b_see_identical_observations_and_decide_differently(rec_cfg):
    a = _run(rec_cfg, "L1:order_A", "goal_aware")
    b = _run(rec_cfg, "L1:order_B", "goal_aware")
    da = next(d for d in a["decisions"] if "observation_digest" in d)
    db = next(d for d in b["decisions"] if "observation_digest" in d)
    assert da["observation_digest"] == db["observation_digest"] and da["t"] == db["t"]
    assert da["decision"] == "pick_place" and db["decision"] == "leave"
    assert a["stable_goal_completion"] and b["stable_goal_completion"]
    assert a["final_order"] == "A" and b["final_order"] == "B"


def test_supervisor_never_sees_the_coworker(rec_cfg):
    import inspect
    from simulation import persistent
    for cls in (GoalAwarePolicy, RepeatOnChangePolicy, OnePassPolicy):
        assert "coworker" not in inspect.getsource(cls).lower()
    assert "xfrc_applied" not in inspect.getsource(persistent.PersistentEpisode.observe)


# ---------------------------------------------------------------------------------------------- milestone 2


@pytest.fixture(scope="module")
def sk_cfg():
    return load_config(ROOT / "configs" / "skills.yaml")


# dev_2 of the v0.8 challenge (results/v0.8/skills/heldout.json), including its planner seed: the recipe's +90 deg
# grasp makes the final lowering depend on the arm posture the planner picks (7/10 seeds succeed on this layout;
# the 3 failures are all "lower: pose IK did not converge", docs/research/v0.8-results.md).
DEV2 = dict(rail_center=(0.45, 0.20), rail_yaw_deg=0.0, gap=0.0033613822534917, along=0.013649953175490424,
            goal=(0.45, -0.20), side=-1, seed=5)


def test_fixture_frame_is_mirror_consistent(sk_cfg):
    """u points to the nearer rail end and v from the rail to the box, so a mirrored layout has the same
    fixture coordinates."""
    a = SkillEpisode(sk_cfg, Setup.relative("a", **DEV2))
    b = SkillEpisode(sk_cfg, Setup.relative("b", **{**DEV2, "along": -DEV2["along"]}))   # other rail end
    c = SkillEpisode(sk_cfg, Setup.relative("c", **{**DEV2, "side": 1}))                 # other side
    pa, pb, pc = (e.to_fixture(e.box_state()["position"]) for e in (a, b, c))
    assert pa == pytest.approx(pb, abs=1e-6) and pa == pytest.approx(pc, abs=1e-6)
    ga, gb = a.resolve_slide({"face": "-u", "distance": 0.1}), b.resolve_slide({"face": "-u", "distance": 0.1})
    assert ga["normal"][0] == pytest.approx(-gb["normal"][0], abs=1e-9)  # pushes toward each layout's nearer end


def test_ordinary_grasp_is_rejected_next_to_the_rail_at_every_swept_yaw(sk_cfg):
    ep = SkillEpisode(sk_cfg, Setup.relative("dev2", **DEV2))
    checks = [ep.grasp_check(y) for y in sk_cfg["challenge"]["yaw_sweep_deg"]]
    assert not any(c["feasible"] for c in checks)
    assert all(c["kind"] == "geometric" for c in checks)
    far = SkillEpisode(sk_cfg, Setup.relative("far", **{**DEV2, "gap": 0.04}))
    assert far.grasp_check(0.0)["feasible"]


def test_worst_violation_is_zero_for_valid_configurations(sk_cfg):
    ep = SkillEpisode(sk_cfg, Setup.relative("dev2", **DEV2))
    ep._configure_checker("free")
    v, pair = ep.checker.worst_violation(ep.start_q)
    assert v == 0.0 and pair == ""


def test_recipe_roundtrip_and_execution_on_dev2(sk_cfg, tmp_path):
    cand = {"slides": [{"kind": "slide", "face": "-u", "contact": "far_edge", "edge_margin": 0.0,
                        "contact_offset": 0.0, "distance": 0.11088238295333358, "hand": "along_face",
                        "height": 0.02756487628343206}], "grasp_yaw_rel_deg": 90.0}   # results/v0.8/skills/recipe.json
    path = tmp_path / "recipe.json"
    save_recipe(path, cand, {"discovery_seed": 0})
    loaded = load_recipe(path)
    assert loaded["slides"][0]["contact"] == "far_edge" and loaded["grasp_yaw_rel_deg"] == 90.0
    stock = rollout(sk_cfg, Setup.relative("dev2", **DEV2), {"slides": [], "grasp_yaw_rel_deg": 0.0})
    assert not stock["success"] and stock["failure_stage"] == "descend"
    r = rollout(sk_cfg, Setup.relative("dev2", **DEV2), loaded)
    assert r["success"] and r["forbidden_contact_steps"] == 0 and r["placement_error_mm"] < 10
    s = r["slides"][0]
    assert s["outcome"] == "done" and s["grasp_after"]["feasible"] and s["moved_mm"] > 80
    assert s["box_after"]["tilt_deg"] < 10


def test_fresh_rollouts_start_from_the_same_state(sk_cfg):
    s = Setup.relative("dev2", **DEV2)
    assert SkillEpisode(sk_cfg, s).start_digest() == SkillEpisode(sk_cfg, copy.deepcopy(s)).start_digest()


def test_body_quat_override_orients_the_rail(sk_cfg):
    s = Setup.relative("r", (0.45, 0.2), 30.0, 0.02, 0.0, (0.45, -0.2))
    ep = SkillEpisode(sk_cfg, s)
    R = ep.engine.data.xmat[ep.fixture_body].reshape(3, 3)
    assert np.degrees(np.arctan2(R[1, 0], R[0, 0])) == pytest.approx(30.0, abs=1e-6)

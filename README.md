# TIWIZI Robotics: a robot-arm simulation lab

*Tiwizi* is the Amazigh (Algerian Tamazight) tradition of a community working together on a shared
task. Here it stands for humans and robots/AI working together.

![Franka Panda picks up a 1.15 kg block, carries it around an obstacle and places it (torque MPC with a disturbance observer; GIF plays at 2x)](docs/media/pick_place_obstacle.gif)

TIWIZI Robotics is a simulation lab for a 7-joint Franka Emika Panda arm in MuJoCo, written in Python.
Today it has joint-space PID, MPC and computed-torque controllers, a torque MPC with a disturbance
observer, collision-aware motion planning (RRT-Connect with a checked 20 mm clearance), and physical
pick-and-place where the box moves only through simulated contact and friction, recovery when a coworker
moves the part or changes the order, and a learned dynamics model (world model) that predicts the arm and
the box and can be planned with. Every result below comes
from a reproducible script in this repository, and failures and limitations are reported next to
successes.

[Physics Lab](physics-lab/) includes offline 3D prediction demos, video tracking and Panda forecasts. The [proposed tabletop workstation](hardware/v1/) includes CAD, a parts list and assembly drawings. Both the [early arm design](hardware/v0/) and the workstation are unbuilt.

## What each version added

Numbers are measured in simulation (MuJoCo 3.16, 2 ms physics step). Full tables, methods and caveats are
in [`docs/research/`](docs/research/) and [`docs/reference.md`](docs/reference.md).

| version | what it added | key measured result |
|---|---|---|
| v0.1 | Joint PID outer loop on the Panda's position servos | Max tracking error 3.4 mrad on the demo motion; steady-state error ~0.1 mrad |
| v0.2 | Joint-space MPC (OSQP) on the servo setpoints | Kept a too-fast reference at 1.06x the joint speed limit (PID: 1.43x), but tracked worse than PID (7.8 vs 3.4 mrad) and fell back to PID on 275 of 450 updates in the wrist test (43 after the v0.3 fix) |
| v0.3 | Torque-motor Panda, computed-torque control (CTC), torque MPC, Cartesian reaching | Torque MPC max error 0.0028 mrad on the demo; under a 30 N push it deflected 12.1 mrad (CTC 35.2 mrad), with no integral action ([report](docs/research/v0.3-results.md)) |
| v0.4 | Feasibility-checked trajectories, disturbance observer, offset-free torque MPC | 30 N push: CTC 35.2 → 3.14 mrad and torque MPC 12.1 → 3.62 mrad with the observer; MPC peak speed 0.9955x the limit ([report](docs/research/v0.4-results.md)) |
| v0.5 | Collision-aware planning: RRT-Connect, clearance-checked edges, shortcutting, multiple IK postures | Planning 20/20 seeds in each obstacle scene (wall: 0.26 s median); 24/24 executions within 0.1 mm with 0 contact steps; the unplanned direct moves collided 8/8 ([report](docs/research/v0.5-results.md)) |
| v0.5.1 | Demo video; wall changed between episodes, replan | 6 wall variants x 5 seeds: the old plan was invalid in 20/30 episodes, replanning succeeded 30/30, and all 60 executions (torque MPC and CTC) reached the target with 0 contact steps ([brief](docs/research/v0.5.1-demo-brief.md)) |
| v0.5.2 | Collision-checker fix: exact box-box distances | MuJoCo 3.16 misses box-box contacts inside the margin; 3 of 113 v0.5 plans came within 18.5-19.9 mm of a 20 mm clearance. After the fix every plan keeps ≥ 20 mm at its samples ([report](docs/research/v0.5.2-results.md)). Still present in MuJoCo 4.0.1; reported upstream as [google-deepmind/mujoco#4030](https://github.com/google-deepmind/mujoco/issues/4030) |
| v0.6 | Physical pick-and-place (free box, contact and friction only), event-based supervisor, payload study | 120/120 episodes placed within 10 mm (4 controller configurations x 3 unmodelled masses up to 1.15 kg x 10 cases, half around an obstacle), max placement error 3.4 mm, 0 forbidden contacts. Without the observer the clearance dropped to 14.8 mm at 1.15 kg. Depends on the contact solver: with MuJoCo's default cone the 1.15 kg block slipped out 6/6 ([report](docs/research/v0.6-results.md)) |
| v0.7 | Local browser workbench over the same backends: live view, console, replay, math inspectors, guided experiments | Rendering 11 ms per 960x600 frame; physics timestep unchanged by the UI ([report](docs/research/v0.7-results.md), [guide](docs/workbench-guide.md)) |
| v0.8 | Recovery when a coworker moves the part or changes the order; a searched slide-then-grasp skill for a rail fixture | Goal-aware recovery kept the goal in 21/23 episodes (re-place on any change: 18/23 with 9 unnecessary picks; one pass: 12/23). Searched recipe 2/7 on a frozen held-out set vs 1/7 for the stock grasp. Every count re-run on Windows matched the original Linux runs ([report](docs/research/v0.8-results.md)) |
| v0.9 | Learned dynamics model (world model): 5-network ensemble trained on 259k simulated steps; MPPI planning with it | Hand position predicted 0.2 s ahead within 1.7 mm (median), 0.5 s within 8.8 mm; at 1 s ~50 mm and at 3 s it fails (~0.75 m). MPPI planning only with the learned model reached 14/15 targets within 5 mm (median 2.9 mm; MPC on MuJoCo's true model: 15/15, 0.014 mm), not in real time (40 ms per 20 ms step on a GPU) ([report](docs/research/v0.9-results.md)) |

<table>
<tr>
<td width="50%"><img src="docs/media/world_model_ghost.gif" alt="Blue ghost arm: the learned model's open-loop prediction from the recorded torques, drawn over the real MuJoCo run; it restarts from the real state every second"></td>
<td width="50%"><img src="docs/media/recovery_ab_decision.gif" alt="The same physical change under two work orders: the robot repairs the placement under order A and leaves it under order B"></td>
</tr>
<tr>
<td>World model (v0.9): the blue ghost is the learned model's prediction, fed the same torques with no corrections and reset to the real state every 1 s, over a held-out MuJoCo episode. 2x speed.</td>
<td>Recovery (v0.8): a coworker slides the part. Under order A the robot puts it back; under order B the same move already satisfies the order and the robot leaves it. 2x speed.</td>
</tr>
<tr>
<td width="50%"><img src="docs/media/planning_wall_replan.gif" alt="The planner routes the hand over a wall; then the wall is made taller, the old path is rejected and a new path is planned (GIF plays at 2x)"></td>
<td width="50%"><img src="docs/media/negative_control_weak_grip.gif" alt="Negative control: with the original 2.5 N gripper the block does not lift and the supervisor rejects the episode"></td>
</tr>
<tr>
<td>Planning over a wall (v0.5.2). Then the wall is made taller: the old path is rejected (red) and a new one is planned (green). 2x speed.</td>
<td>Negative control (v0.6): with the original 2.5 N gripper squeeze the block does not rise, and the supervisor rejects the episode at lift.</td>
</tr>
</table>

## How to run

Windows, Python 3.13, CPU only. From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe main.py                                            # viewer: PID through joint waypoints
.\.venv\Scripts\python.exe main.py --controller torque_mpc                    # pid | mpc | ctc | torque_mpc
.\.venv\Scripts\python.exe main.py --config configs\planning_demo.yaml        # planned motion around a wall
.\.venv\Scripts\python.exe pick_place.py --controller torque_mpc --case dev_obstacle_1   # pick-and-place around an obstacle
.\.venv\Scripts\python.exe benchmark.py                                       # controller benchmark -> results\ (~12 min)
.\.venv\Scripts\python.exe recovery.py --demo                                # v0.8 recovery demo
.\.venv\Scripts\python.exe -m pytest tests -v                                 # 273 tests (~3-5 min)
```

The v0.9 world model needs PyTorch (`pip install torch`; GPU setup in
[`docs/GPU_RUNBOOK.md`](docs/GPU_RUNBOOK.md)); its commands are in
[`docs/research/v0.9-results.md`](docs/research/v0.9-results.md).

Every command, option and experiment script is listed in [`docs/reference.md`](docs/reference.md).

## Workbench

```powershell
.\.venv\Scripts\python.exe workbench.py          # opens http://127.0.0.1:8765 (or double-click Workbench.bat)
```

A local browser UI (no internet, no extra dependencies) over the same backends as the command-line tools:
a live MuJoCo view, run controls, a command console, scene editing, recording and replay, and inspectors
that show the torque-MPC objective and constraints, the dynamics and the planner at any recorded moment.
See [`docs/workbench-guide.md`](docs/workbench-guide.md).

![Workbench: the MPC inspector on a recorded moment](docs/research/figures/v0.7-05_replay_mpc_inspector.jpg)

## Repository layout

```
main.py, benchmark.py, pick_place.py, ...   command-line entry points
workbench.py, workbench/                    v0.7 browser workbench (front end only)
simulation/     engine (MjSpec scene building, stepping), runner, kinematics, benchmarks, pick-and-place supervisor,
                persistent episodes and slide skills (v0.8)
world_model/    v0.9 learned dynamics model: data collection, training, evaluation, ghost video, MPPI
controllers/    PID, servo MPC, CTC, torque MPC, disturbance observer, prediction models
planning/       collision checker, RRT-Connect, shortcutting, IK candidates, motion planner
tasks/          references: joint waypoints, trajectory timing, Cartesian reaching, pick-and-place segments
robots/         Panda description; robots/models/ is the unmodified MuJoCo Menagerie model
environments/   MuJoCo scenes (table, wall, narrow passage, pick-and-place, ...)
configs/        all settings (YAML); nothing is tuned in code
tests/          pytest suite, headless
tools/          audits, profiling, plotting, video rendering, GIF cutting
docs/           research reports, workbench guide, technical guide (PDF), demo media
```

## Roadmap

- **Longer, more useful imagination.** The world model is accurate to ~0.5 s. Next: more and more varied
  data, physically constrained rollouts, and real-time MPPI on the GPU.
- **Camera-based models on GPU.** Perception from rendered images instead of simulator ground truth.
- **Real hardware: coming soon.**

Results will be added here as each step is measured.

## License

Free for any noncommercial use (personal, educational, academic, research, nonprofit): use, copy and
modify it as you wish, with no credit required. Commercial use needs written permission. See
[`LICENSE`](LICENSE).

The Panda model comes from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(`franka_emika_panda/`, commit `d7b481b`) and keeps its own Apache-2.0 license; see
`robots/models/franka_emika_panda/LICENSE`.

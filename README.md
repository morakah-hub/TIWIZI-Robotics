# Robotics Lab

A modular robotics simulation platform built on MuJoCo and Python. **v0.1** runs
a physically simulated Franka Emika Panda (7-DOF) on a table. A closed-loop
joint controller moves the arm smoothly between three joint configurations, and
MuJoCo's built-in interactive viewer shows the result.

All motion is produced by MuJoCo physics: the controller sends commands to the
Panda's actuators and `mj_step` integrates the dynamics. Joint positions are
written directly only once, to set the initial state.

## Setup (Windows PowerShell)

Requires Python 3.13 (`py -0p` lists installed versions). From the project folder:

```powershell
cd C:\Users\rkhmh\robotics-lab
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The commands below call `.\.venv\Scripts\python.exe` directly, so you don't need
to activate the environment. If you prefer to activate it, run
`.\.venv\Scripts\Activate.ps1` and then use plain `python`. If PowerShell blocks
the script, first run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Run the simulation

```powershell
.\.venv\Scripts\python.exe main.py
```

A MuJoCo window opens. The arm cycles home → left → right → home, taking 3 s
per move and holding each pose for 1 s. The red sphere marks where the
fingertips are heading. Close the window to exit.

Other options:

```powershell
.\.venv\Scripts\python.exe main.py --duration 20                      # stop after 20 simulated seconds
.\.venv\Scripts\python.exe main.py --environment empty                 # robot on the floor, no table
.\.venv\Scripts\python.exe main.py --headless --duration 12            # no window; print a tracking summary
.\.venv\Scripts\python.exe main.py --config configs\default.yaml       # explicit config file
```

Viewer controls (MuJoCo built-in): left-drag rotates the view, right-drag pans,
and the scroll wheel zooms. Space pauses. Double-click a body to select it, then
Ctrl + right-drag pushes it with a force; the controller will pull it back. Tab
and Shift+Tab toggle the side panels.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

## Project layout

```
main.py                  CLI entry point (viewer or headless)
configs/default.yaml     environment, waypoints, timing, controller gains
environments/*.xml       scenes (table, empty, obstacles) with a robot_mount site and target marker
robots/panda.py          Panda description: joint/actuator names, home pose, model loading
robots/models/franka_emika_panda/   official MuJoCo Menagerie model (unmodified, see SOURCE.txt)
simulation/engine.py     builds the scene (environment + robot via MjSpec), steps physics, reads state
simulation/runner.py     control loop: task -> controller -> actuators -> mj_step; viewer and headless modes
controllers/base.py      controller interface
controllers/pid.py       joint-space PID outer loop on the Panda's position servos
tasks/joint_target.py    minimum-jerk trajectories through joint waypoints
tests/test_simulation.py automated tests
```

`controllers/mpc.py`, `tasks/reach.py` and `tasks/pick_place.py` are
placeholders for later versions.

## Model source and license

The Panda model comes from
[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
(`franka_emika_panda/`, commit `d7b481b`). It is licensed under Apache-2.0; see
`robots/models/franka_emika_panda/LICENSE`.

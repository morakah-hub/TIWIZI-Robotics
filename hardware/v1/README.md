# TIWIZI-Hardware-v1

**Proposed hardware • unbuilt.** A tabletop workstation for robot-learning research: one 5-axis arm first, an identical second arm later. Nothing here has been bought, printed, wired or moved.

`TIWIZI-Hardware-v0` and the simulation in `TIWIZI-Robotics` are separate and unchanged.

| Start here | What it is |
|---|---|
| `drawings/share_screen.png` | One screen to share |
| `docs/design.md` | Decisions, loads, tolerances, two-arm layout, SO-101 comparison, checks, open decisions |
| `docs/assembly_instructions.pdf` | Step-by-step assembly with pictures |
| `bom/bom.csv` | Parts, prices, links, cost scenarios, exclusions |
| `station/step/station_1_arm.step`, `station_2_arm.step` | Whole workstation |
| `arm/step/arm_pick_250.step` | Arm alone, at the 250 mm pick |
| `arm/step/part_*.step`, `station/step/part_*.step` | Every printed part and the board |
| `station/board_drill_pattern.dxf` | Board holes |
| `station/frames.json` | Where everything is: stations, modules, tags, cameras, hand-off point |
| `markers/marker_sheet_letter.pdf` | AprilTags to print at 100 % |
| `sim/station_1arm.xml`, `station_2arm.xml` | MuJoCo models |

## Change the design

Edit `params.py` (sizes, fits, ratings, limits) or `station/frames.json` (layout), then run from this folder:

```
pip install cadquery vtk matplotlib numpy scipy mujoco opencv-python
python arm/arm.py                 # parts, assemblies, weights
python station/station.py         # board, modules, frame, whole station
python calc/loads.py              # joint loads
python calc/positioning.py        # backlash, build error, grip
python checks/run_checks.py       # limits, overlaps, hand-off (several minutes)
python checks/insertion.py        # can each servo and link slide into place
python markers/make_markers.py    # tags
python sim/build_mjcf.py          # MuJoCo models
python sim/check_sim.py           # gravity cross-check, scripted pick, tag test
python bom/make_bom.py
python drawings/draw.py           # dimensioned drawings
python drawings/renders.py        # pictures
python docs/make_assembly_pdf.py  # needs Google Chrome
python drawings/share_screen.py   # needs Google Chrome
python calc/so101_compare.py PATH_TO/SO-ARM100   # needs a clone of TheRobotStudio/SO-ARM100
```

These were run on Linux with Python 3. They have not been run on Windows.

## Bring it into Onshape

1. In a **private** document: **Insert > Import**, choose `arm/step/arm_pick_250.step`, and keep it as an assembly.
2. Fix `base_housing`. Group the parts of each moving link: turret + mast + shoulder servo, upper arm + elbow servo, forearm + wrist servo, yoke + roll servo, flange + tool.
3. Add revolute mates: yaw at the origin (vertical), shoulder 30 mm forward and 150 mm up, elbow 150 mm along the upper arm, wrist 150 mm along the forearm, roll along the tool, jaw on the gripper servo.
4. Set mate limits from `LIMITS` in `params.py`.
5. For the workstation, place two copies of the same arm at S1 and S2 from `station/frames.json`. Do not mirror the second one.

STEP files hold fixed shapes. The editable source is `arm/arm.py` and `station/station.py`. The Onshape steps have not been tried.

## Credit

Servo dimensions and the SO-101 base pattern were measured from the CAD in [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0). None of its files are copied here.

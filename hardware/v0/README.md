# TIWIZI-Hardware-v0

**Proposed hardware • unbuilt.** A 4-axis tabletop pick-and-place arm. Nothing here has been bought, printed, wired or moved.

This folder is separate from the simulation in `TIWIZI-Robotics` and changes nothing there.

| Start here | What it is |
|---|---|
| `drawings/share_screen.png` | One screen to share |
| `docs/design.md` | Decisions, loads, ratings, control modes, limits, open decisions |
| `docs/bench_experiment.md` | First bench test: backlash and position under load |
| `drawings/side_view.svg` | Dimensioned side view |
| `cad/step/arm_pick_300.step` | Assembly for Onshape or any CAD program |
| `bom/bom.csv` | Parts, prices, links, contingency, exclusions |

## Change the design

Edit `params.py` (lengths, masses, ratings, joint limits), then from this folder:

```
pip install cadquery matplotlib
python calc/loads.py             # loads and 4/5/6-axis comparison -> calc/loads.csv
python calc/positioning.py       # backlash and reach budget -> calc/positioning.json
python drawings/side_view.py     # dimensioned drawing
python cad/arm.py                # assembly and part STEP files
python checks/run_checks.py      # collisions, clearance, tipping, cables (about 1 min)
python checks/crosscheck_loads.py
python bom/make_bom.py
```

## Bring it into Onshape

1. In a private document: **Insert > Import**, choose `cad/step/arm_pick_300.step`, and keep it as an assembly.
2. Fix `base_plate` and `base_housing`. Group the parts of each moving link.
3. Add revolute mates in this order: yaw axis at the origin (vertical), shoulder at z = 150 mm, elbow 165 mm along the upper arm, wrist 165 mm along the forearm.
4. Set mate limits from `LIMITS` in `params.py`.

The STEP file has fixed geometry. The editable source is `cad/arm.py`.

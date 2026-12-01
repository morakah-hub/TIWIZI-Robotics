# Draft: upstream report to google-deepmind/mujoco

Status: posted on 2026-12-01 as https://github.com/google-deepmind/mujoco/issues/4030. Reproduction script: `tools/repro_box_box_margin.py` (plain MuJoCo, no
project code). Related open issue: #2471 ("Intermittent box-box contact with positive contact margin",
MuJoCo 3.3.0, nearly aligned boxes). This report is a different, deterministic case: the small box is
near an edge of the large box, at arbitrary orientation. Post as a new issue that links #2471.

---

**Title:** Box-box collision misses margin contacts (and misreports `contact.dist` by up to ~6 mm) when the closest features are near a box edge

### My setup

MuJoCo 3.16.0 and 4.0.1 (identical results), Python bindings, Windows 11.

### What's happening? What did you expect?

A small box (free joint) near a large fixed box with `margin="0.02"`. `mj_geomDistance` gives an exact
gap of about 2 mm, well inside the 20 mm margin, but `mj_collision` produces **no contact**. I expected
one contact with `contact.dist` equal to the gap.

Random sampling (exact gap uniform in 1–19 mm, uniform random orientation of the small box,
2000 poses per region, seed 0):

| small box position | missed contacts | `contact.dist` − exact gap (reported contacts) |
|---|---|---|
| above the face interior | 0 / 2000 | 0.00 mm |
| within ±15 mm of one edge | 134 / 2000 (6.7%) | −2.68 to +5.60 mm; error > 1 mm in 2.8% |

Penetration is always detected; only contacts inside the margin are affected. In a separate audit of
44,000 robot poses (Menagerie Panda near box/cylinder obstacles and a plane), margin contacts of every
other pair type in my scenes (mesh-box, mesh-cylinder, mesh-plane, box-cylinder, box-plane) matched
`mj_geomDistance`; only box-box failed.

Why it matters: planners commonly use `geom_margin` as a clearance check. With box-shaped fingertips
(e.g. the MuJoCo Menagerie Franka Panda), configurations 1–2 mm from an obstacle pass a 20 mm
clearance check.

### Steps for reproduction

```python
import mujoco
XML = """
<mujoco><worldbody>
  <geom name="big" type="box" size="0.275 0.02 0.13" margin="0.02"/>
  <body name="small" pos="0 0 1"><freejoint/>
    <geom name="small" type="box" size="0.0085 0.004 0.0085"/></body>
</worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
d.qpos[:] = [-0.11007, 0.032, -0.13742, -0.79212, 0.14083, -0.24559, 0.54074]
mujoco.mj_kinematics(m, d)
print("exact gap [m]:", mujoco.mj_geomDistance(m, d, 0, 1, 0.5, None))   # ~0.00229
mujoco.mj_collision(m, d)
print("contacts:", d.ncon)                                               # 0, expected 1
```

A second pose and the sampling above are in the attached script (`repro_box_box_margin.py`).

### Workaround

For box-box pairs that a bounding-box test cannot rule out, call `mj_geomDistance` instead of
trusting margin contacts.

---

Checklist before posting:
- [ ] Re-run `tools/repro_box_box_margin.py` on the newest MuJoCo release and update the versions above.
- [ ] Search open issues again for "box margin" / "box-box" (last checked 2026-12-01: #2471, #3755 related).
- [ ] Attach the script (paste it into the issue or link the file in the public repo).

"""Minimal, standalone reproduction: MuJoCo box-box margin contacts missed near a box edge.

Plain MuJoCo, two boxes, no project code. A small box (the size of the Panda's fingertip pad, free
joint) is placed so that its exact distance to a large fixed box (mj_geomDistance) is a known gap
between 1 and 19 mm. The large box has margin = 20 mm, so mj_collision should report a contact with
contact.dist == gap for every pose.

Part 1 checks two fixed poses found in the project (both ~2 mm from the large box: no contact).
Part 2 samples random orientations of the small box in two regions of the large box's top face:
  - interior: the small box is above the face, well inside its edges
  - edge:     the small box is near or beyond one edge of the face
and counts missed contacts and the error of contact.dist in each.

    python tools/repro_box_box_margin.py [--samples 2000] [--seed 0]

Used for the upstream report: docs/mujoco_issue_draft.md.
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

MARGIN = 0.02
XML = """
<mujoco>
  <worldbody>
    <geom name="big" type="box" size="{size}" margin="{margin}"/>
    <body name="small" pos="0 0 1">
      <freejoint/>
      <geom name="small" type="box" size="0.0085 0.004 0.0085"/>
    </body>
  </worldbody>
</mujoco>
"""

# (name, large-box half-sizes, small-box qpos) found in the project; both are ~2 mm from the big box.
FIXED_POSES = [
    ("table-like slab", "0.55 0.5 0.02", [-0.23622, 0.51011, 0.03059, 0.34661, -0.07087, 0.9184, -0.17717]),
    ("wall-like slab", "0.275 0.02 0.13", [-0.11007, 0.032, -0.13742, -0.79212, 0.14083, -0.24559, 0.54074]),
]


def build(size: str):
    m = mujoco.MjModel.from_xml_string(XML.format(size=size, margin=MARGIN))
    return m, mujoco.MjData(m)


def contacts(m, d):
    mujoco.mj_collision(m, d)
    return [d.contact[i].dist for i in range(d.ncon)]


def place_at_gap(m, d, xy, quat, gap):
    """Put the small box at (x, y) with orientation quat, moved along +z until its exact gap is `gap`."""
    z = 0.1
    for _ in range(50):
        d.qpos[:] = [xy[0], xy[1], z, *quat]
        mujoco.mj_kinematics(m, d)
        g = mujoco.mj_geomDistance(m, d, 0, 1, 0.5, None)
        if abs(g - gap) < 1e-6:
            return g
        z += gap - g
    return g


def sweep(rng, samples: int, region: str):
    half = (0.3, 0.3, 0.02)  # large box: 0.6 x 0.6 m top face, 4 cm thick
    m, d = build(" ".join(map(str, half)))
    missed, errs = 0, []
    for _ in range(samples):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        if region == "interior":
            xy = rng.uniform(-0.2, 0.2, 2)
        else:  # within +-15 mm of the x = +0.3 edge
            xy = [half[0] + rng.uniform(-0.015, 0.015), rng.uniform(-0.2, 0.2)]
        gap = rng.uniform(0.001, 0.019)
        g = place_at_gap(m, d, xy, quat, gap)
        dist = contacts(m, d)
        if not dist:
            missed += 1
        else:
            errs.append(min(dist) - g)
    return missed, np.array(errs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--samples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    print(f"MuJoCo {mujoco.__version__}; margin {MARGIN * 1000:.0f} mm on the large box")

    print("\nPart 1: fixed poses")
    for name, size, q in FIXED_POSES:
        m, d = build(size)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        gap = mujoco.mj_geomDistance(m, d, 0, 1, 0.5, None)
        dist = contacts(m, d)
        print(f"  {name}: exact gap {gap * 1000:.2f} mm -> {len(dist)} contacts "
              f"{[round(x * 1000, 2) for x in dist]}")

    print(f"\nPart 2: random orientations, exact gap uniform in [1, 19] mm, {args.samples} per region")
    rng = np.random.default_rng(args.seed)
    for region in ("interior", "edge"):
        missed, errs = sweep(rng, args.samples, region)
        line = f"  {region:8s}: missed {missed}/{args.samples} ({100 * missed / args.samples:.1f}%)"
        if errs.size:
            line += (f"; contact.dist - gap over reported contacts: {errs.min() * 1000:+.2f} .. "
                     f"{errs.max() * 1000:+.2f} mm, |err| > 1 mm in {np.mean(np.abs(errs) > 1e-3) * 100:.1f}%")
        print(line)


if __name__ == "__main__":
    main()

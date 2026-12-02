r"""v0.8 replay video from actual runs (offscreen MuJoCo -> H.264 MP4 through ffmpeg).

    .\.venv\Scripts\python.exe tools\render_v08_video.py            # -> results\v0.8\video\v0.8_demo.mp4

Every clip is an ordinary episode re-run deterministically with the committed code and configs (the same
commands as the headless runs; the replay recomputes them, it does not edit any state):
  1. Milestone 1, side by side: the same coworker move A -> B with work order A (left) and B (right).
  2. Milestone 1 + 2: the coworker slides the part next to the rail; the ordinary grasp cannot be planned;
     the supervisor runs the frozen recipe and restores the order.
  3. Milestone 2 on dev_2: the ordinary grasp's rejected proposal (pose + reason), one failed alternative
     from the search log, and the discovered recipe (goal distance before/after the slide, grasp check).
  4. The frozen recipe on a setup that was not used during discovery.
Needs ffmpeg on PATH. On Linux without a display, run under Xvfb with MUJOCO_GL=glfw.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from render_demo_video import font  # noqa: E402
import recovery  # noqa: E402
from simulation.runner import load_config  # noqa: E402
from simulation.skills import CartesianSegment, SkillEpisode, load_recipe, top_down_rotation  # noqa: E402
from skill_discovery import OUT as SKILLS_OUT, setup_from_dict  # noqa: E402

VERSION = "v0.8"
W, H, FPS = 1280, 540, 25


class Stream:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset",
                                   "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
        self.frames = 0

    def add(self, img: Image.Image) -> None:
        self.p.stdin.write(np.asarray(img.convert("RGB"), dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


BIG, SMALL = font(22), font(16)


def panel(rgb: np.ndarray, title: str, lines: list[str], status: str = "") -> Image.Image:
    img = Image.fromarray(rgb).convert("RGBA")
    w, h = img.size
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle((0, 0, w, 36), fill=(0, 0, 0, 160))
    d.text((10, 7), title, font=BIG, fill=(255, 255, 255, 255))
    if status:
        d.rectangle((0, 36, w, 60), fill=(0, 0, 0, 130))
        d.text((10, 39), status, font=SMALL, fill=(255, 230, 150, 255))
    if lines:
        bh = 22 * len(lines) + 12
        d.rectangle((0, h - bh, w, h), fill=(0, 0, 0, 160))
        for i, ln in enumerate(lines):
            d.text((10, h - bh + 6 + 22 * i), ln, font=SMALL, fill=(235, 235, 235, 255))
    d.text((w - 50, h - 22 - (22 * len(lines) + 12 if lines else 0)), VERSION, font=SMALL, fill=(255, 220, 120, 255))
    return Image.alpha_composite(img, layer).convert("RGB")


def card(stream: Stream, title: str, lines: list[str], seconds: float) -> None:
    img = Image.new("RGB", (W, H), (18, 28, 40))
    d = ImageDraw.Draw(img)
    d.text((50, 130), title, font=BIG, fill=(255, 255, 255))
    for i, ln in enumerate(lines):
        d.text((50, 180 + 28 * i), ln, font=SMALL, fill=(210, 220, 230))
    for _ in range(int(seconds * FPS)):
        stream.add(img)


class Cam:
    def __init__(self, ep, w, h, lookat=(0.48, 0.02, 0.45), distance=1.25, azimuth=205.0, elevation=-38.0):
        m = ep.engine.model
        m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
        self.r = mujoco.Renderer(m, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:], self.cam.distance, self.cam.azimuth, self.cam.elevation = lookat, distance, azimuth, elevation

    def render(self, data) -> np.ndarray:
        self.r.update_scene(data, self.cam)
        return self.r.render()

    def close(self):
        self.r.close()


def last_decision(ep) -> str:
    if not getattr(ep, "decisions", None):
        return "waiting for the work order"
    d = ep.decisions[-1]
    return f"t={d['t']:.1f} s {d['decision'].upper()}: {d['reason']}"


def goal_line(ep) -> str:
    o = ep.orders.current(ep.engine.time)
    if o is None:
        return "no work order yet"
    p, _ = ep.object_pose()
    return f"order {o.label} -> part {1e3 * np.linalg.norm(p - o.target3d(ep.z_rest)):.1f} mm from target (tolerance 10 mm)"


# ---------------------------------------------------------------------------------------------- clips


def clip_side_by_side(stream: Stream, speed: float) -> dict:
    cfg = load_config(recovery.CONFIG)
    specs = {s["id"]: s for s in recovery.case_list(cfg)}
    eps = [recovery.build(cfg, specs[c], "goal_aware") for c in ("L1:order_A", "L1:order_B")]
    cams = [Cam(e, W // 2, H) for e in eps]
    every = max(1, int(round(speed / (FPS * eps[0].engine.dt))))
    for e in eps:
        e.start()
    alive = [True, True]
    try:
        while any(alive):
            frames = []
            for i, (e, c) in enumerate(zip(eps, cams)):
                label = ["LEFT: work order stays A", "RIGHT: order revised to B"][i]
                frames.append(panel(c.render(e.engine.data), label,
                                    [goal_line(e), last_decision(e)[:88]],
                                    f"t = {e.engine.time:5.1f} s ({speed:.0f}x)  phase {e.phase:<15} attempts {len(e.jobs)}"))
            img = Image.new("RGB", (W, H))
            img.paste(frames[0], (0, 0))
            img.paste(frames[1], (W // 2, 0))
            ImageDraw.Draw(img).line((W // 2, 0, W // 2, H), fill=(255, 255, 255), width=2)
            stream.add(img)
            for i, e in enumerate(eps):
                for _ in range(every):
                    if alive[i] and not e.advance():
                        alive[i] = False
                        break
        res = [e.finish() for e in eps]
    finally:
        for c in cams:
            c.close()
    return {"A": res[0]["stable_goal_completion"], "B": res[1]["stable_goal_completion"],
            "attempts": [r["pick_attempts"] for r in res]}


def run_rendered(stream: Stream, ep, title: str, lines_fn, speed: float, hold: float = 2.0, lookat=None) -> dict:
    cam = Cam(ep, W, H, **({"lookat": lookat} if lookat else {}))
    every = max(1, int(round(speed / (FPS * ep.engine.dt))))

    def frame(e):
        if e.steps % every == 0:
            stream.add(panel(cam.render(e.engine.data), title, lines_fn(e),
                             f"t = {e.engine.time:5.1f} s ({speed:g}x)  phase {e.phase:<15} forbidden contact steps {e.forbidden_steps}"))
    try:
        res = ep.run(on_step=frame)
        last = panel(cam.render(ep.engine.data), title, lines_fn(ep, final=res), "")
        for _ in range(int(hold * FPS)):
            stream.add(last)
    finally:
        cam.close()
    return res


def clip_rail_recipe(stream: Stream, speed: float) -> dict:
    cfg = load_config(recovery.ROOT / "configs" / "recovery_rail.yaml")
    specs = {s["id"]: s for s in recovery.case_list(cfg)}
    ep = recovery.build(cfg, specs["R1:into_slot"], "goal_aware+recipe")

    def lines(e, final=None):
        out = [goal_line(e), last_decision(e)[:150]]
        if e.jobs:
            j = e.jobs[-1]
            out.append(f"attempt {j['index']}: {j.get('method', '...')}" + (f" -> {j['outcome']}" if "outcome" in j else ""))
        if final is not None:
            out.append("RESULT: " + ("order A restored, stable" if final["stable_goal_completion"] else "goal NOT met"))
        return out
    return run_rendered(stream, ep, "M1 + M2: coworker slides the part next to the rail; supervisor uses the saved recipe",
                        lines, speed, lookat=(0.47, 0.0, 0.45))


def skill_lines(label):
    def lines(e, final=None):
        out = [label]
        for s in e.slide_log:
            ga = s.get("grasp_after")
            head = f"slide {s['action']['face']} ({s['action'].get('contact', 'free')} contact): "
            if "moved_mm" not in s:  # measured when the slide ends
                out.append(head + f"in progress; goal distance before {s['goal_distance_before_mm']:.0f} mm")
                continue
            out.append(head + f"box moved {s['moved_mm']:.0f} mm; goal distance {s['goal_distance_before_mm']:.0f} -> "
                       f"{s['goal_distance_after_mm']:.0f} mm"
                       + ("" if ga is None else f"; ordinary grasp plannable after it: {'YES' if ga['feasible'] else 'no'}"))
        if final is not None:
            out.append("RESULT: " + (f"placed {final['placement_error_mm']:.1f} mm from the goal, 0 forbidden contacts"
                                     if final["success"] else f"FAILED at {final['failure_stage']}: {final['failure_reason'][:100]}"))
        return out
    return lines


def clip_rejection(stream: Stream, cfg, setup) -> dict:
    """The ordinary grasp: approach executes, the descent is rejected; show the proposed pose and the reason."""
    ep = SkillEpisode(cfg, setup)
    cam = Cam(ep, W, H, lookat=(0.46, 0.17, 0.45), distance=0.75, azimuth=240.0, elevation=-35.0)
    try:
        res = ep.run(on_step=lambda e: e.steps % 2 == 0 and stream.add(panel(
            cam.render(e.engine.data), "M2 dev_2: the ordinary grasp (box 3.4 mm from the rail)",
            ["approach executes; the straight descent beside the rail is checked before it moves"],
            f"t = {e.engine.time:4.1f} s  phase {e.phase}")))
        # Proposed (rejected) grasp pose, drawn in a scratch copy (never the plant).
        g = ep.pp["grasp"]
        st = ep.box_state()
        R = top_down_rotation(np.radians(st["yaw_deg"]))
        grasp = np.asarray(st["position"]) + [0, 0, g["height_above_center"]]
        seg = CartesianSegment.plan(ep.kin, ep.ref.reference(ep.engine.time).q, grasp, R, 1.5, ep.limits)
        scratch = mujoco.MjData(ep.engine.model)
        scratch.qpos[:] = ep.engine.data.qpos
        scratch.qpos[ep.engine.arm_qpos_adr] = seg.end
        mujoco.mj_forward(ep.engine.model, scratch)
        img = panel(cam.render(scratch), "PROPOSED grasp pose (rejected by the planner, never executed)",
                    [f"rejected at {res['failure_stage']}: {res['failure_reason'][:110]}",
                     "every robot-fixture pair keeps the project's 20 mm planning clearance; no grasp angle passes here"])
        for _ in range(int(4 * FPS)):
            stream.add(img)
    finally:
        cam.close()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=str(ROOT / "results" / "v0.8" / "video" / "v0.8_demo.mp4"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; use --overwrite or --output")
    stream = Stream(out)
    log = {}
    card(stream, "Robotics Lab v0.8: goal-conditioned recovery and a discovered manipulation skill",
         ["Franka Panda in MuJoCo; CTC + disturbance observer, RRT-Connect planner, v0.6 contact monitor.",
          "KNOWN WORLD: the box pose is MuJoCo ground truth. The box moves only through contact and friction.",
          "The coworker is a scripted external force on the box (evaluator side; the robot never sees it).",
          "Every clip below is an actual run of the committed code (deterministic re-run)."], 5)
    card(stream, "1. Same physical change, different work order",
         ["The robot places the part at A. The coworker slides it to B. At the decision point both runs have",
          "identical observations (same digest). Left: the order is still A -> restore. Right: the order was",
          "revised to B -> accept the coworker's work. Played at 2x."], 4)
    log["side_by_side"] = clip_side_by_side(stream, 2.0)
    card(stream, "2. The part ends up next to the rail",
         ["The coworker slides the placed part into the slot 3.4 mm from the rail. The ordinary grasp cannot be",
          "planned there (20 mm clearance). The supervisor loads the frozen recipe found in milestone 2 and",
          "executes it from the current state. Played at 2x."], 4)
    r = clip_rail_recipe(stream, 2.0)
    log["rail_recipe"] = {"stable": r["stable_goal_completion"], "final_mm": r["final_distance_mm"]}
    cfg = load_config(ROOT / "configs" / "skills.yaml")
    frozen = json.loads((SKILLS_OUT / "heldout.json").read_text())
    dev2 = setup_from_dict(next(d for d in frozen["dev"] if d["name"] == "dev_2"))
    card(stream, "3. Milestone 2 on dev_2: what the search had to get past",
         ["a) the ordinary grasp: its descent is rejected before moving; the proposed pose is shown",
          "b) one failed alternative from the search log (executed, measured, rejected)",
          "c) the discovered recipe on the same setup"], 4)
    r = clip_rejection(stream, cfg, dev2)
    log["stock"] = r["failure_reason"]
    trials = [json.loads(l) for l in open(SKILLS_OUT / "trials.jsonl")]
    alt = next((t for t in trials if t["setup"] == "dev_2" and "tipping" in (t.get("failure_reason") or "")), None)
    if alt:
        cand = alt["candidate"]
        ep = SkillEpisode(cfg, dev2, cand["slides"], grasp_yaw_rel_deg=cand["grasp_yaw_rel_deg"])
        r = run_rendered(stream, ep, f"M2 search trial #{alt['trial']} (failed alternative, from trials.jsonl)",
                         skill_lines("fingers ACROSS the push: the box tips (the monitor counts the contacts)"), 1.0,
                         lookat=(0.48, 0.12, 0.45))
        log["alternative"] = {"trial": alt["trial"], "failure": r["failure_reason"]}
    recipe = load_recipe(SKILLS_OUT / "recipe.json")
    ep = SkillEpisode(cfg, dev2, recipe["slides"], grasp_yaw_rel_deg=recipe["grasp_yaw_rel_deg"])
    r = run_rendered(stream, ep, "M2 discovered recipe on dev_2: far-edge slide along the rail, then the ordinary grasp",
                     skill_lines("recipe.json (seed 0, 210 trials): -u face, far-edge contact, 111 mm, fingers along the face, grasp +90 deg"),
                     1.5, hold=3.0, lookat=(0.48, 0.02, 0.45))
    log["recipe_dev2"] = {"success": r["success"], "placement_mm": r.get("placement_error_mm")}
    sec = json.loads((SKILLS_OUT / "secondary_dev_2.json").read_text())["setups"]
    unused = setup_from_dict(next(s for s in sec if s["name"] == "sec_dev_2_translated"))
    card(stream, "4. The frozen recipe on a setup not used during discovery",
         ["Rail and box translated by (-50, +50) mm (dev_2's transformation rules, generated after discovery).",
          "Recipe loaded from JSON, discovery off. The stock grasp and the yaw sweep are rejected on this setup."], 3)
    ep = SkillEpisode(cfg, unused, recipe["slides"], grasp_yaw_rel_deg=recipe["grasp_yaw_rel_deg"])
    r = run_rendered(stream, ep, "Frozen recipe on sec_dev_2_translated (unused during discovery)",
                     skill_lines("same recipe.json, executed from this setup's own fixture frame"), 1.5, hold=3.0,
                     lookat=(0.43, 0.05, 0.45))
    log["recipe_unused"] = {"success": r["success"], "placement_mm": r.get("placement_error_mm")}
    stream.close()
    print(json.dumps(log, indent=1, default=float))
    print(f"wrote {out} ({stream.frames} frames, {stream.frames / FPS:.0f} s)")


if __name__ == "__main__":
    main()

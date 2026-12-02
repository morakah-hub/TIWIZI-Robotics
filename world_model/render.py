"""3-D "ghost" video: the learned model's imagination drawn over the real run.

Solid: what MuJoCo's physics did in a held-out episode (replayed from the recorded states).
Translucent blue: the learned model's open-loop prediction from the real state at the start of each
3-second window, fed the same recorded actions and never corrected inside the window. At every
window start the ghost is reset to the real state, so the video shows the drift growing from zero
again and again.

Both are drawn in render-only MjData copies (as the workbench replay does); no simulation is run here.

    .\\.venv\\Scripts\\python.exe -m world_model.render --model checkpoints\\<run>\\model.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tools import render_demo_video as base
from world_model.collect import ROOT, load_wm_config, make_plant
from world_model.evaluate import EEKinematics, dataset_path, held_out
from world_model.model import WorldModel, pick_device
from world_model.state import BP, Q, StateIO

GHOST_RGBA = np.array([0.15, 0.55, 1.0, 0.45], dtype=np.float32)
GHOST_EMISSION = 0.6
DT = 0.02


def imagine_windows(model: WorldModel, ep: dict, window: int, device) -> np.ndarray:
    """Ghost states for the whole episode: open-loop windows of `window` steps, each starting from the
    real state. Ensemble mean."""
    S, A = ep["states"], ep["actions"]
    ghost = np.empty_like(S[:len(A) + 1])
    for t0 in range(0, len(A), window):
        h = min(window, len(A) - t0)
        r = model.rollout(torch.as_tensor(S[t0:t0 + 1], device=device),
                          torch.as_tensor(A[t0:t0 + h][None], device=device))
        ghost[t0:t0 + h + 1] = r.mean(0)[0].cpu().numpy()
    return ghost


def render_clip(video, wm, ep, ghost, title, lines, window, camera, frame_every=2):
    plant = make_plant(wm["base"], ep["case"])
    m = plant.model
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, video.w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, video.h)
    io = StateIO.from_engine(plant)
    real, imag = mujoco.MjData(m), mujoco.MjData(m)
    q0 = plant.data.qpos.copy()
    renderer = mujoco.Renderer(m, video.h, video.w)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = camera
    opt, pert = mujoco.MjvOption(), mujoco.MjvPerturb()
    fk = EEKinematics(wm)
    S = ep["states"]
    try:
        for t in range(0, len(ghost), frame_every):
            real.qpos[:] = io.write_qpos(S[t], q0)
            imag.qpos[:] = io.write_qpos(ghost[t], q0)
            mujoco.mj_forward(m, real)  # render-only copies: poses and light positions
            mujoco.mj_forward(m, imag)
            renderer.update_scene(real, cam)
            scn = renderer.scene
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(m, imag, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
            for i in range(n0, scn.ngeom):
                scn.geoms[i].rgba[:] = GHOST_RGBA
                scn.geoms[i].emission = GHOST_EMISSION
            k = t % window
            ee = 1e3 * np.linalg.norm(fk(ghost[t, Q]) - fk(S[t, Q]))
            box = 1e3 * np.linalg.norm(ghost[t, BP] - S[t, BP])
            status = (f"t = {t * DT:4.1f} s   imagining for {k * DT:4.2f} s (reset every {window * DT:g} s)   "
                      f"hand error {ee:6.1f} mm   box error {box:6.1f} mm")
            video.emit(video.annotate(renderer.render(), title, lines, status))
    finally:
        renderer.close()


def choose(eps: list[dict], kind: str, min_steps: int) -> dict:
    cands = [e for e in eps if e["kind"] == kind and len(e["actions"]) >= min_steps]
    if kind == "pick_place":  # prefer a successful episode around the obstacle
        cands.sort(key=lambda e: (not e.get("success"), e["case"].get("environment") != "pick_place_obstacle"))
    return cands[0]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "world_model.yaml"))
    p.add_argument("--output")
    p.add_argument("--window", type=int, default=150, help="model steps per imagination window (150 = 3 s)")
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    wm = load_wm_config(args.config)
    dev = pick_device(args.device)
    model = WorldModel.load(args.model, dev)
    eps = held_out(model, dataset_path(model))
    out = Path(args.output or ROOT / "results" / "v0.9" / Path(args.model).parent.name / "ghost.webp")
    out.parent.mkdir(parents=True, exist_ok=True)
    base.VERSION = "v0.9"
    video = base.Video(SimpleNamespace(output=str(out), width=args.width, height=args.height, fps=args.fps,
                                       frames_dir=None))
    label = "multi-step" if model.extra.get("multistep") else "one-step"
    common = ["Solid: MuJoCo physics (held-out episode, never seen in training).",
              f"Blue ghost: learned dynamics model ({label} training), fed the same torques, no corrections;",
              f"it restarts from the real state every {args.window * DT:g} s."]
    video.card("Learned dynamics model (world model) vs. real physics",
               ["A neural network ensemble learned the arm's and the box's 20 ms dynamics from simulated data.",
                "The ghost shows what it imagines will happen, up to 3 s ahead, from the motor torques alone.",
                "Where it drifts away from the solid arm, the model is wrong."], 3.0)
    camera = ([0.40, 0.0, 0.68], 2.0, 205.0, -20.0)
    for kind, title in (("pick_place", "v0.9 world model: pick-and-place (torque MPC), 1x"),
                        ("explore", "v0.9 world model: random arm motions with torque noise, 1x")):
        ep = choose(eps, kind, args.window)
        ghost = imagine_windows(model, ep, args.window, dev)
        info = f"case: mass {ep['case']['mass']:.2f} kg, {ep['case'].get('environment', 'pick_place')}" if kind == "pick_place" else \
            f"torque noise {ep['noise_fraction'] * 100:.0f}% of the limit"
        render_clip(video, wm, ep, ghost, title, common + [info], args.window, camera)
    video.stream.close()
    print(f"wrote {out} ({video.stream.frames} frames, {video.stream.frames / args.fps:.1f} s)")


if __name__ == "__main__":
    main()

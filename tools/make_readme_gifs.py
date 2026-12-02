"""Cut the README GIFs in docs/media/ from the rendered demo videos.

Sources are the renders in results/ (git-ignored): animated WebP at 25 fps from
tools/render_demo_video.py, tools/render_pick_place_video.py and world_model/render.py, and the MP4 from
tools/render_v08_video.py. ffmpeg cannot decode animated WebP, so Pillow reads those frames; MP4 frames
are decoded by ffmpeg. ffmpeg then builds each GIF with a per-clip palette. The ranges below are frame
indices (WebP) or seconds (MP4); check them against a contact sheet if a render changes.

    .\\.venv\\Scripts\\python.exe tools\\make_readme_gifs.py [--only NAME ...]

ffmpeg comes from PATH or from the imageio-ffmpeg package (pip install imageio-ffmpeg).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FPS = 25

# name -> source, ranges (WebP: (first, last) frame, inclusive; MP4: (start s, end s)), keep every nth
# frame, speed-up, seconds to hold the last frame, width in pixels
GIFS = {
    "pick_place_obstacle.gif": ("results/video/v0.6_pick_place.webp", [(14, 349)], 2, 2.0, 0.0, 600),
    "planning_wall_replan.gif": ("results/video/v0.5.2_demo.webp", [(13, 262), (326, 403)], 2, 2.0, 0.0, 600),
    "negative_control_weak_grip.gif": ("results/video/v0.6_pick_place.webp", [(350, 426)], 1, 1.0, 2.0, 600),
    # v0.8 A/B demo: same physical change, different work order (the MP4 already plays at 2x)
    "recovery_ab_decision.gif": ("results/v0.8/video/v0.8_demo.mp4", [(13.0, 27.0)], 2, 2.0, 1.5, 720),
    # v0.9 ghost: learned model (blue) vs MuJoCo (solid), 1 s open-loop windows; pick-and-place clip
    # (render: python -m world_model.render --model checkpoints\wm_big_h10\model.pt --window 50
    #  --output results\v0.9\wm_big_h10\ghost_1s.webp)
    "world_model_ghost.gif": ("results/v0.9/wm_big_h10/ghost_1s.webp", [(2, 327)], 3, 2.0, 1.0, 600),
}


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        sys.exit("ffmpeg not found: install it or `pip install imageio-ffmpeg`")
    return imageio_ffmpeg.get_ffmpeg_exe()


def extract_frames(src: Path, ranges, every: int, tmp: Path, ffmpeg: str) -> int:
    k = 0
    if src.suffix.lower() == ".webp":
        im = Image.open(src)
        for first, last in ranges:
            for i in range(first, min(last, im.n_frames - 1) + 1, every):
                im.seek(i)
                im.convert("RGB").save(tmp / f"f{k:05d}.png")
                k += 1
        return k
    for j, (start, end) in enumerate(ranges):
        part = tmp / f"part{j}"
        part.mkdir()
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{start}", "-to", f"{end}", "-i", str(src),
                        "-vf", f"fps={SOURCE_FPS / every:g}", str(part / "g%05d.png")], check=True)
        for f in sorted(part.glob("g*.png")):
            f.rename(tmp / f"f{k:05d}.png")
            k += 1
    return k


def make_gif(src: Path, ranges, every: int, speed: float, hold: float, width: int, out: Path, ffmpeg: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        k = extract_frames(src, ranges, every, tmp, ffmpeg)
        fps = SOURCE_FPS / every * speed
        last = tmp / f"f{k - 1:05d}.png"
        for _ in range(int(round(hold * fps))):
            shutil.copy(last, tmp / f"f{k:05d}.png")
            k += 1
        graph = (f"scale={width}:-2:flags=lanczos,split[a][b];"
                 "[a]palettegen=max_colors=128:stats_mode=diff[p];"
                 "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
                        "-i", str(tmp / "f%05d.png"), "-filter_complex", graph,
                        "-loop", "0", str(out)], check=True)
    print(f"{out.relative_to(ROOT)}: {k} frames, {k / fps:.1f} s at {speed:g}x of the source "
          f"(last frame held {hold:g} s), {out.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", nargs="+", help="GIF names to (re)make (default: all)")
    p.add_argument("--out-dir", default="docs/media")
    args = p.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_exe()
    for name, (src, ranges, every, speed, hold, width) in GIFS.items():
        if args.only and name not in args.only:
            continue
        if not (ROOT / src).exists():
            print(f"skip {name}: {src} not found (render it first)")
            continue
        make_gif(ROOT / src, ranges, every, speed, hold, width, out_dir / name, ffmpeg)


if __name__ == "__main__":
    main()

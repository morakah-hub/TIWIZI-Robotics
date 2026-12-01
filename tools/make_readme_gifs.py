"""Cut the README GIFs in docs/media/ from the rendered demo videos in results/video/.

The renders (tools/render_demo_video.py, tools/render_pick_place_video.py) are animated WebP at
25 fps, real time. ffmpeg cannot decode animated WebP, so Pillow reads the frames and ffmpeg
builds each GIF with a per-clip palette. Frame ranges are listed below so the GIFs can be
regenerated after a new render; check them against a contact sheet if the render changes.

    .\\.venv\\Scripts\\python.exe tools\\make_readme_gifs.py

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

# name -> (source video, [(first frame, last frame inclusive)], keep every nth frame, speed-up,
#          seconds to hold the last frame)
GIFS = {
    "pick_place_obstacle.gif": (
        "results/video/v0.6_pick_place.webp", [(14, 349)], 2, 2.0, 0.0),
    "planning_wall_replan.gif": (
        "results/video/v0.5.2_demo.webp", [(13, 262), (326, 403)], 2, 2.0, 0.0),
    "negative_control_weak_grip.gif": (
        "results/video/v0.6_pick_place.webp", [(350, 426)], 1, 1.0, 2.0),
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


def make_gif(src: Path, ranges, every: int, speed: float, hold: float, out: Path, width: int,
             ffmpeg: str) -> None:
    im = Image.open(src)
    with tempfile.TemporaryDirectory() as tmp:
        k = 0
        for first, last in ranges:
            for i in range(first, min(last, im.n_frames - 1) + 1, every):
                im.seek(i)
                im.convert("RGB").save(Path(tmp) / f"f{k:05d}.png")
                k += 1
        fps = SOURCE_FPS / every * speed
        last = Path(tmp) / f"f{k - 1:05d}.png"
        for _ in range(int(round(hold * fps))):
            shutil.copy(last, Path(tmp) / f"f{k:05d}.png")
            k += 1
        graph = (f"scale={width}:-2:flags=lanczos,split[a][b];"
                 "[a]palettegen=max_colors=128:stats_mode=diff[p];"
                 "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
                        "-i", str(Path(tmp) / "f%05d.png"), "-filter_complex", graph,
                        "-loop", "0", str(out)], check=True)
    print(f"{out.relative_to(ROOT)}: {k} frames, {k / fps:.1f} s at {speed:g}x (last frame held {hold:g} s), "
          f"{out.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--width", type=int, default=600)
    p.add_argument("--out-dir", default="docs/media")
    args = p.parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = ffmpeg_exe()
    for name, (src, ranges, every, speed, hold) in GIFS.items():
        make_gif(ROOT / src, ranges, every, speed, hold, out_dir / name, args.width, ffmpeg)


if __name__ == "__main__":
    main()

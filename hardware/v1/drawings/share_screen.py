"""One 1920 x 1080 picture to share. Needs Google Chrome.  python drawings/share_screen.py"""
import pathlib, subprocess, shutil, base64; ROOT = pathlib.Path(__file__).resolve().parents[1]; D = ROOT/"drawings"
b = lambda n, t: f"data:image/{t};base64,{base64.b64encode((D/n).read_bytes()).decode()}"
H = f"""<!doctype html><meta charset=utf-8><style>*{{box-sizing:border-box}}body{{margin:0;width:1920px;height:1080px;background:#fff;color:#1d2733;font:22px/1.35 'DejaVu Sans',Arial,sans-serif;padding:34px 44px;position:relative;overflow:hidden}}
h1{{font-size:42px;margin:0}}.tag{{position:absolute;right:44px;top:36px;background:#b04510;color:#fff;font-weight:bold;font-size:26px;padding:9px 20px;border-radius:8px}}.sub{{color:#4d5966;margin:6px 0 0;font-size:23px}}
.g{{display:grid;grid-template-columns:1050px 1fr;gap:34px;margin-top:20px}}img{{display:block;width:100%}}h2{{font-size:25px;margin:0 0 8px}}.cap{{font-size:19px;color:#4d5966;margin:2px 0 0}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:7px 8px;border-bottom:1px solid #d5dbe1;font-size:20.5px;vertical-align:top}}th{{background:#eef2f6}}.no{{margin:14px 0 0;background:#fbece4;border-radius:8px;padding:12px 16px;font-size:20.5px}}</style>
<h1>TIWIZI v1: modular robotics research workstation</h1><div class=tag>Proposed hardware • unbuilt</div><p class=sub>One arm first, an identical second arm later. All figures are calculated or simulated, none measured.</p>
<div class=g><div><img style="height:646px;object-fit:cover;object-position:50% 72%" src="{b('view_station_2arm.png','png')}"><p class=cap>900 x 600 mm board, M6 every 50 mm, swappable modules, six tags. Both arms shown.</p>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:8px"><div style="height:212px"><img style="height:212px;object-fit:cover;object-position:50% 52%" src="{b('view_handoff.png','png')}"></div><div><h2>Hand-off</h2><p style="margin:0;font-size:20.5px">Arms 500 mm apart share a 40 x 200 mm strip of table and one point in the air, 183 mm up. Only one arm may enter the middle 170 mm, except to hand over.</p></div></div></div>
<div><img style="width:74%;margin:0 auto" src="{b('arm_side_view_plain.svg','svg+xml')}">
<table><tr><th>100 g at 250 mm</th><th>v1 arm</th><th>SO-101 (12 V)</th></tr><tr><td>Shoulder holds, % of rating</td><td><b>45 %</b>, with spring</td><td>87 %</td></tr><tr><td>Price</td><td>$318, one arm</td><td><b>$259</b>, leader + follower</td></tr><tr><td>LeRobot</td><td>Same joints, untested</td><td><b>Built in</b></td></tr><tr><td>Proven</td><td>No</td><td><b>Yes</b></td></tr></table>
<p class=no><b>Recommendation:</b> for imitation learning now, buy the SO-101 kit and bolt it to this workstation. Build only the v1 shoulder module first, to measure stiffness, heat and backlash.</p></div></div>"""
if __name__ == "__main__":
    h = pathlib.Path("/tmp/share.html"); h.write_text(H); o = D/"share_screen.png"
    # Shows: One-screen summary of the proposed, unbuilt v1 workstation: CAD render, hand-off pose, dimensioned arm side view and a short comparison with the SO-101.
    # Methods:
    # 1. The pictures are the CAD renders and the scale drawing in this folder.
    # 2. Shoulder loads for both arms use the same hold calculation, the SO-101 from its published simulation model.
    # 3. Prices are listed prices before shipping and tax.
    subprocess.run([shutil.which("google-chrome") or shutil.which("chromium") or "chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--window-size=1920,1080", f"--screenshot={o}", str(h)], check=True, capture_output=True); print(o)

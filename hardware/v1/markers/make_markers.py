"""AprilTag 36h11 sheets at 1:1 scale. Writes markers/tag_*.png and markers/marker_sheet_letter.pdf (print at 100 %, check the 100 mm bar)."""
import sys, pathlib, json; ROOT = pathlib.Path(__file__).resolve().parents[1]
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.backends.backend_pdf import PdfPages
FR = json.load(open(ROOT/"station/frames.json")); D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
def tag(i, px=512): return cv2.aruco.generateImageMarker(D, int(i), px)
def page(items, title):
    fig = plt.figure(figsize=(8.5, 11)); W, H = 215.9, 279.4; ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    ax.text(12, H-14, title, fontsize=11, weight="bold", va="center"); ax.text(12, H-20, "Print at 100 % (no fit to page). Cut on the grey line; the black square's centre is the tag origin.", fontsize=8, va="center")
    ax.plot([12, 112], [12, 12], color="k", lw=1.2); [ax.plot([x, x], [10, 14], color="k", lw=1.2) for x in (12, 112)]; ax.text(116, 12, "must measure 100.0 mm", fontsize=8, va="center")
    for (i, size, label), (cx, cy) in items:
        s = size/2; ax.imshow(tag(i), cmap="gray", vmin=0, vmax=255, extent=(cx-s, cx+s, cy-s, cy+s), interpolation="nearest", zorder=2); m = s*1.0/8*1.6+s
        ax.add_patch(plt.Rectangle((cx-m, cy-m), 2*m, 2*m, fc="none", ec="0.7", lw=.6)); ax.text(cx, cy-m-3.5, label, fontsize=8, ha="center", va="center")
    return fig
if __name__ == "__main__":
    T = FR["tags"]; S = T["size"]
    for i in list(T["board"])+[T["tool_tag"]["id"]]: cv2.imwrite(str(ROOT/f"markers/tag_{i}.png"), cv2.copyMakeBorder(tag(i), 64, 64, 64, 64, cv2.BORDER_CONSTANT, value=255))
    pos = [(60, 215), (155, 215), (60, 135), (155, 135), (60, 55), (155, 55)]
    with PdfPages(ROOT/"markers/marker_sheet_letter.pdf") as pdf:
        pdf.savefig(page([((i, S, f"ID {i}: world x {xy[0]:+d}, y {xy[1]:+d} mm, {S:.0f} mm tag"), p) for (i, xy), p in zip(T["board"].items(), pos)], "TIWIZI v1 board tags, family tag36h11"))
        t = T["tool_tag"]; pdf.savefig(page([((t["id"], t["size"], f"ID {t['id']}: tool tag, {t['size']:.0f} mm"), (60, 215))], "TIWIZI v1 tool tag, family tag36h11"))
    plt.close("all")

#!/usr/bin/env python3
"""Turn the generated full-body studio images into transparent game sprites and
portrait crops.

Run from projects/kc-chase:  python3 tools/build_assets.py
Inputs:  assets/raw-<id>.png  (white background)
Outputs: assets/<id>.png (full-body sprite, 420px tall), assets/portrait-<id>.png (300x400)
"""
import os
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage
import cv2

BASE = os.path.join(os.path.dirname(__file__), "..", "assets")
IDS = ["sikk", "haon", "nowi", "jmin", "vang"]


def white_bg_mask(rgb):
    """Pixels connected to the image border that are near pure white."""
    a = rgb.astype(np.int16)
    mn = a.min(axis=2)
    mx = a.max(axis=2)
    white = (mn >= 236) & ((mx - mn) <= 14)
    lab, num = ndimage.label(white)
    border = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]]))) - {0}
    return np.isin(lab, list(border))


def clean_alpha(fg):
    """Keep the main body only, erode 1px and feather so the white halo disappears."""
    lab, num = ndimage.label(fg)
    sizes = ndimage.sum(fg, lab, range(1, num + 1))
    keep = [i + 1 for i in range(num) if sizes[i] > 2000]
    fg = np.isin(lab, keep)
    er = ndimage.binary_erosion(fg, iterations=1)
    al = Image.fromarray((er * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    return np.asarray(al).astype(np.uint8)


def cutout(cid):
    im = Image.open(os.path.join(BASE, f"raw-{cid}.png")).convert("RGB")
    rgb = np.asarray(im)
    bg = white_bg_mask(rgb)
    alpha = clean_alpha(~bg)
    if cid == "jmin":
        alpha = remove_jmin_shadow(rgb, alpha)
    rgba = np.dstack([rgb, alpha])
    out = Image.fromarray(rgba, "RGBA")
    return out.crop(out.getbbox())


def remove_jmin_shadow(rgb, alpha):
    """jmin's photo has a soft lavender floor shadow under the sneakers.
    GrabCut with the shadow marked probable background removes it cleanly."""
    fg = alpha > 128
    gc = np.full(fg.shape, cv2.GC_BGD, np.uint8)
    gc[fg] = cv2.GC_PR_FGD
    a = rgb.astype(int)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    zone = np.zeros(fg.shape, bool)
    zone[int(rgb.shape[0] * 0.76):, :] = True
    shadowish = zone & (alpha > 60) & (mn > 60) & ((mx - mn) < 80)
    gc[shadowish] = cv2.GC_PR_BGD
    gc[fg & (mx < 90)] = cv2.GC_FGD
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, gc, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
    fg2 = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
    er = ndimage.binary_erosion(fg2, iterations=1)
    al = Image.fromarray((er * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    return np.asarray(al).astype(np.uint8)


def sprite_and_portrait(cid, cut):
    h = 420
    w = round(cut.width * h / cut.height)
    cut.resize((w, h), Image.LANCZOS).save(os.path.join(BASE, f"{cid}.png"))
    # head and torso portrait for the roster card
    ch = int(cut.height * 0.50)
    por = cut.crop((0, 0, cut.width, ch))
    por = por.crop(por.getbbox())
    tw, th = 300, 400
    sc = max(tw / por.width, th / por.height)
    p2 = por.resize((round(por.width * sc), round(por.height * sc)), Image.LANCZOS)
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    canvas.alpha_composite(p2, ((tw - p2.width) // 2, max(0, th - p2.height)))
    canvas.save(os.path.join(BASE, f"portrait-{cid}.png"))


def main():
    for cid in IDS:
        cut = cutout(cid)
        cut.save(os.path.join(BASE, f"cut-{cid}.png"))  # intermediate, not committed
        sprite_and_portrait(cid, cut)
        print(cid, "cut", cut.size, "sprite+portrait saved")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import math
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
GT_DIR = ROOT / "data" / "ground_truth"
FIG_DIR = ROOT / "figures"


def _leaf_polygon(width=900, height=600, margin=70, rng=None):
    if rng is None:
        rng = random.Random(1)
    cx, cy = width // 2, height // 2
    rx, ry = width * 0.42, height * 0.36
    points = []
    for k in range(120):
        theta = 2 * math.pi * k / 120
        ripple = 1 + 0.04 * math.sin(5 * theta) + 0.025 * math.cos(9 * theta)
        x = cx + rx * ripple * math.cos(theta)
        y = cy + ry * ripple * math.sin(theta)
        # pointed leaf tip on right side
        if math.cos(theta) > 0.88:
            x += 35 * math.cos(theta)
        points.append((x, y))
    return points


def generate_leaf_image(filename: str, n_lesions: int, severity: str, seed: int):
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    w, h = 900, 600
    bg = np.ones((h, w, 3), dtype=np.uint8) * 245
    # subtle background texture
    noise = np_rng.normal(0, 2, size=(h, w, 1))
    bg = np.clip(bg + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(bg).convert("RGB")
    draw = ImageDraw.Draw(img)

    leaf_poly = _leaf_polygon(w, h, rng=rng)
    leaf_color = (93 + rng.randint(-8, 8), 155 + rng.randint(-7, 7), 65 + rng.randint(-6, 6))
    draw.polygon(leaf_poly, fill=leaf_color)

    # leaf mask for lesion placement
    leaf_mask_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(leaf_mask_img).polygon(leaf_poly, fill=255)
    leaf_mask = np.asarray(leaf_mask_img) > 0

    # main vein and lateral veins
    draw.line([(130, h//2 + 15), (760, h//2 - 20)], fill=(67, 118, 45), width=7)
    for x in range(220, 720, 85):
        direction = -1 if (x//85) % 2 == 0 else 1
        y0 = h//2 + rng.randint(-20, 20)
        y1 = y0 + direction * rng.randint(95, 150)
        draw.line([(x, y0), (x + rng.randint(80, 120), y1)], fill=(73, 125, 50), width=4)

    # slight blur for leaf texture
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))
    draw = ImageDraw.Draw(img)

    lesion_mask = Image.new("L", (w, h), 0)
    ldraw = ImageDraw.Draw(lesion_mask)
    lesion_records = []

    ys, xs = np.where(leaf_mask)
    placed = []
    attempts = 0
    while len(placed) < n_lesions and attempts < n_lesions * 100:
        attempts += 1
        idx = rng.randrange(len(xs))
        x, y = int(xs[idx]), int(ys[idx])
        if not (110 < x < 790 and 80 < y < 520):
            continue
        # avoid too much overlap
        if any((x-px)**2 + (y-py)**2 < 32**2 for px, py, *_ in placed):
            continue
        if severity == "low":
            r = rng.randint(10, 18)
        elif severity == "moderate":
            r = rng.randint(14, 26)
        else:
            r = rng.randint(18, 35)
        elong = rng.uniform(0.65, 1.35)
        angle = rng.uniform(0, math.pi)
        placed.append((x, y, r, elong, angle))

    # draw irregular lesion ellipses as polygons
    for i, (x, y, r, elong, angle) in enumerate(placed, start=1):
        pts = []
        npts = rng.randint(18, 28)
        for k in range(npts):
            theta = 2 * math.pi * k / npts
            rr = r * (1 + rng.uniform(-0.18, 0.16))
            ex = rr * math.cos(theta) * elong
            ey = rr * math.sin(theta) / elong
            xr = x + ex * math.cos(angle) - ey * math.sin(angle)
            yr = y + ex * math.sin(angle) + ey * math.cos(angle)
            pts.append((xr, yr))
        lesion_color = (86 + rng.randint(-15, 10), 52 + rng.randint(-10, 10), 28 + rng.randint(-7, 7))
        halo = [(x + 1.25*(px-x), y + 1.25*(py-y)) for px, py in pts]
        draw.polygon(halo, fill=(155, 140, 62))
        draw.polygon(pts, fill=lesion_color)
        ldraw.polygon(pts, fill=255)
        lesion_records.append({"image": filename, "expected_lesion_id": i, "expected_centroid_x": x, "expected_centroid_y": y, "radius_px": r})

    # Add camera-like texture/noise
    arr = np.asarray(img).astype(float)
    arr += np_rng.normal(0, 4.0, size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    img.save(RAW_DIR / filename)
    lesion_mask.save(GT_DIR / filename.replace('.png', '_lesion_mask.png'))
    return lesion_records


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    for path in list(RAW_DIR.glob('*.png')) + list(GT_DIR.glob('*.png')):
        path.unlink()
    all_records = []
    specs = [
        ("leaf_01_low.png", 9, "low", 11),
        ("leaf_02_moderate.png", 18, "moderate", 22),
        ("leaf_03_high.png", 31, "high", 33),
        ("leaf_04_clustered.png", 24, "high", 44),
    ]
    for spec in specs:
        all_records.extend(generate_leaf_image(*spec))
    pd.DataFrame(all_records).to_csv(GT_DIR / "expected_lesions.csv", index=False)


if __name__ == "__main__":
    main()

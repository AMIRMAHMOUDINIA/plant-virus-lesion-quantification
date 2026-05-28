from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import KDTree
from skimage import color, filters, measure, morphology, exposure
from skimage.segmentation import clear_border


@dataclass
class LesionAnalysisResult:
    image_name: str
    image: np.ndarray
    leaf_mask: np.ndarray
    lesion_mask: np.ndarray
    label_image: np.ndarray
    lesion_table: pd.DataFrame
    summary: dict


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as an RGB array in [0, 1]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img).astype(float) / 255.0


def save_rgb(path: str | Path, image: np.ndarray) -> None:
    """Save an RGB image array."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(image * 255, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def detect_leaf_mask(image: np.ndarray, min_size: int = 5000) -> np.ndarray:
    """Detect the whole leaf region from a light-background RGB image.

    The mask intentionally includes necrotic lesions. This matters because lesion severity
    should be calculated relative to total leaf area, not only healthy green tissue.
    """
    hsv = color.rgb2hsv(image)
    s, v = hsv[..., 1], hsv[..., 2]
    # Separate coloured plant tissue from the pale background. This includes green tissue and brown lesions.
    mask = (s > 0.12) & (v > 0.12)
    mask = morphology.remove_small_objects(mask, max_size=min_size)
    mask = morphology.closing(mask, morphology.disk(6))
    mask = morphology.remove_small_holes(mask, max_size=20000)
    # Synthetic leaves are single objects; convex hull fills internal lesion holes without changing the basic region.
    mask = morphology.convex_hull_image(mask)
    return mask


def segment_lesions(image: np.ndarray, leaf_mask: np.ndarray, min_size: int = 35) -> np.ndarray:
    """Segment necrotic brown lesion-like areas inside the leaf.

    The rule uses colour as well as darkness. This avoids treating dark green veins as lesions,
    which would be a common failure mode in a simple threshold-based approach.
    """
    hsv = color.rgb2hsv(image)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Brown necrotic areas have low hue values, moderate/high saturation, and lower brightness.
    brown_necrosis = (h < 0.16) & (s > 0.25) & (v < 0.62)
    candidate = brown_necrosis & leaf_mask

    # Smooth and clean.
    candidate = morphology.opening(candidate, morphology.disk(2))
    candidate = morphology.closing(candidate, morphology.disk(2))
    candidate = morphology.remove_small_objects(candidate, max_size=min_size)
    candidate = morphology.remove_small_holes(candidate, max_size=50)
    return candidate


def quantify_lesions(lesion_mask: np.ndarray, leaf_mask: np.ndarray) -> tuple[np.ndarray, pd.DataFrame, dict]:
    """Label lesion objects and return a lesion-level table and image-level summary."""
    label_image = measure.label(lesion_mask)
    props = measure.regionprops(label_image)
    rows = []
    for prop in props:
        area = float(prop.area)
        perimeter = float(prop.perimeter) if prop.perimeter > 0 else np.nan
        circularity = (4 * np.pi * area / (perimeter ** 2)) if perimeter and perimeter > 0 else np.nan
        rows.append({
            "lesion_id": int(prop.label),
            "area_px": area,
            "perimeter_px": perimeter,
            "circularity": circularity,
            "eccentricity": float(prop.eccentricity),
            "centroid_y": float(prop.centroid[0]),
            "centroid_x": float(prop.centroid[1]),
            "bbox_min_row": int(prop.bbox[0]),
            "bbox_min_col": int(prop.bbox[1]),
            "bbox_max_row": int(prop.bbox[2]),
            "bbox_max_col": int(prop.bbox[3]),
        })
    table = pd.DataFrame(rows)
    leaf_area = int(np.sum(leaf_mask))
    lesion_area = int(np.sum(lesion_mask))
    if len(table) == 0:
        mean_area = 0.0
        median_area = 0.0
    else:
        mean_area = float(table["area_px"].mean())
        median_area = float(table["area_px"].median())
    summary = {
        "leaf_area_px": leaf_area,
        "lesion_count": int(len(table)),
        "lesion_area_px": lesion_area,
        "severity_percent": 100 * lesion_area / leaf_area if leaf_area else np.nan,
        "mean_lesion_area_px": mean_area,
        "median_lesion_area_px": median_area,
    }
    return label_image, table, summary


def analyse_image(path: str | Path) -> LesionAnalysisResult:
    """Run the full segmentation and quantification workflow on one image."""
    path = Path(path)
    image = read_rgb(path)
    leaf_mask = detect_leaf_mask(image)
    lesion_mask = segment_lesions(image, leaf_mask)
    label_image, lesion_table, summary = quantify_lesions(lesion_mask, leaf_mask)
    summary["image"] = path.name
    return LesionAnalysisResult(path.name, image, leaf_mask, lesion_mask, label_image, lesion_table, summary)


def make_overlay(image: np.ndarray, lesion_mask: np.ndarray, leaf_mask: np.ndarray | None = None) -> np.ndarray:
    """Create an RGB overlay with lesion borders highlighted."""
    overlay = image.copy()
    # Dim non-leaf background slightly.
    if leaf_mask is not None:
        overlay[~leaf_mask] = overlay[~leaf_mask] * 0.9 + 0.1
    boundaries = morphology.dilation(lesion_mask, morphology.disk(2)) ^ lesion_mask
    overlay[boundaries] = np.array([0.95, 0.05, 0.05])
    # Transparent red fill for lesion interiors.
    overlay[lesion_mask] = 0.55 * overlay[lesion_mask] + 0.45 * np.array([0.95, 0.08, 0.05])
    return np.clip(overlay, 0, 1)


def local_density_from_centroids(table: pd.DataFrame, radius: float = 75.0) -> pd.Series:
    """Count neighbouring lesions within a fixed pixel radius."""
    if table.empty:
        return pd.Series(dtype=float)
    coords = table[["centroid_x", "centroid_y"]].to_numpy()
    tree = KDTree(coords)
    counts = [len(tree.query_ball_point(point, radius)) - 1 for point in coords]
    return pd.Series(counts, index=table.index, name="local_lesion_density")

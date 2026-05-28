from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from skimage import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lesion_quantification import analyse_image, make_overlay, save_rgb
from scripts.create_demo_data import main as create_demo_images

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
GT_DIR = ROOT / "data" / "ground_truth"


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def image_grid(paths, output):
    fig, axes = plt.subplots(1, len(paths), figsize=(12, 3.2))
    for ax, path in zip(axes, paths):
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.set_title(path.stem.replace('_', ' '))
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def workflow_figure(result, output):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    axes[0].imshow(result.image)
    axes[0].set_title("Original image")
    axes[1].imshow(result.leaf_mask, cmap="gray")
    axes[1].set_title("Leaf mask")
    axes[2].imshow(result.lesion_mask, cmap="gray")
    axes[2].set_title("Lesion mask")
    axes[3].imshow(make_overlay(result.image, result.lesion_mask, result.leaf_mask))
    axes[3].set_title("Overlay")
    for ax in axes:
        ax.axis('off')
    fig.suptitle("Plant virus local-lesion quantification workflow", y=1.02)
    fig.tight_layout()
    fig.savefig(output, bbox_inches='tight')
    plt.close(fig)


def plot_summary(summary_df):
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    labels = summary_df['image'].str.replace('.png','', regex=False).str.replace('_',' ')
    ax.bar(labels, summary_df['lesion_count'])
    for i, v in enumerate(summary_df['lesion_count']):
        ax.text(i, v + 0.4, str(int(v)), ha='center', va='bottom')
    ax.set_ylabel("Detected local lesions")
    ax.set_title("Detected lesion count by image")
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lesion_count_summary.png", bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.bar(labels, summary_df['severity_percent'])
    for i, v in enumerate(summary_df['severity_percent']):
        ax.text(i, v + 0.05, f"{v:.2f}%", ha='center', va='bottom')
    ax.set_ylabel("Affected leaf area (%)")
    ax.set_title("Estimated lesion severity by image")
    ax.tick_params(axis='x', rotation=25)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "severity_summary.png", bbox_inches='tight')
    plt.close(fig)


def plot_lesion_distribution(all_lesions):
    if all_lesions.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.hist(all_lesions['area_px'], bins=18, edgecolor='black', alpha=0.85)
    ax.set_xlabel("Lesion area (pixels²)")
    ax.set_ylabel("Number of lesions")
    ax.set_title("Distribution of detected lesion areas")
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lesion_size_distribution.png", bbox_inches='tight')
    plt.close(fig)


def validation_plot(summary_df):
    expected = pd.read_csv(GT_DIR / "expected_lesions.csv")
    exp_counts = expected.groupby('image').size().reset_index(name='expected_count')
    merged = summary_df.merge(exp_counts, on='image', how='left')
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    ax.scatter(merged['expected_count'], merged['lesion_count'], s=60)
    lim = [0, max(merged['expected_count'].max(), merged['lesion_count'].max()) + 3]
    ax.plot(lim, lim, linestyle='--', linewidth=1)
    for _, row in merged.iterrows():
        ax.text(row['expected_count'] + 0.2, row['lesion_count'] + 0.2, row['image'].replace('.png',''), fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Expected lesions in synthetic image")
    ax.set_ylabel("Detected lesions")
    ax.set_title("Detection check using synthetic ground truth")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "validation_predicted_vs_expected.png", bbox_inches='tight')
    plt.close(fig)


def main():
    setup_style()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    create_demo_images()

    paths = sorted(RAW_DIR.glob('*.png'))
    image_grid(paths, FIG_DIR / "synthetic_leaf_examples.png")

    all_lesions = []
    summaries = []
    for path in paths:
        result = analyse_image(path)
        lesion_table = result.lesion_table.copy()
        if not lesion_table.empty:
            lesion_table.insert(0, 'image', path.name)
            all_lesions.append(lesion_table)
        summaries.append(result.summary)
        overlay = make_overlay(result.image, result.lesion_mask, result.leaf_mask)
        save_rgb(FIG_DIR / f"lesion_overlay_{path.stem}.png", overlay)
        if path.name == 'leaf_02_moderate.png':
            workflow_figure(result, FIG_DIR / "workflow_overview.png")

    summary_df = pd.DataFrame(summaries).sort_values('image')
    all_lesions_df = pd.concat(all_lesions, ignore_index=True) if all_lesions else pd.DataFrame()
    summary_df.to_csv(PROCESSED_DIR / "image_level_summary.csv", index=False)
    all_lesions_df.to_csv(PROCESSED_DIR / "lesion_level_measurements.csv", index=False)

    plot_summary(summary_df)
    plot_lesion_distribution(all_lesions_df)
    validation_plot(summary_df)

    print("Analysis complete.")
    print(summary_df[['image', 'lesion_count', 'severity_percent']].to_string(index=False))


if __name__ == "__main__":
    main()

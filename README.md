# Plant Virus Lesion Quantification

This repository contains a small Python workflow for quantifying visible local lesions in plant virus bioassay images.

I developed this project as a practical extension of plant virus bioassay training. In local-lesion assays, visible spots on indicator leaves can be counted and measured, which makes the assay suitable for a simple image-analysis workflow. The aim here is not to diagnose a specific virus, but to show how a visual biological response can be converted into reproducible quantitative outputs.

The repository uses synthetic demonstration images. I used synthetic data deliberately so that the project remains fully reproducible and does not include university teaching images, unpublished material, or data that may not be mine to share. The same workflow could be adapted to real local-lesion images, but only after validation against manually annotated examples.

## Biological context

In a mechanical virus bioassay, infected plant tissue is ground in buffer and applied to healthy indicator plants, often with an abrasive to help virus particles enter through small wounds. Depending on the host-virus combination, the plant may develop local lesions, systemic symptoms, or no visible symptoms.

This workflow focuses only on the local-lesion case. It treats visible lesion-like regions as objects that can be segmented, counted, measured, and summarised at image level.

## What the workflow does

The analysis follows a simple structure:

1. Generate or load leaf images.
2. Detect the approximate leaf area.
3. Segment dark necrotic lesion-like regions inside the leaf.
4. Remove very small artefacts.
5. Label individual lesions.
6. Measure lesion area, position, and shape.
7. Calculate image-level severity.
8. Export tables and annotated figures.

The image-level outputs are:

- number of detected lesions,
- total leaf area,
- total lesion area,
- percentage of affected leaf area,
- mean lesion area,
- median lesion area.

The lesion-level outputs include:

- lesion ID,
- area,
- perimeter,
- circularity,
- eccentricity,
- centroid position.

## Repository structure

```text
plant-virus-lesion-quantification/
│
├── README.md
├── requirements.txt
├── environment.yml
├── LICENSE
├── .gitignore
│
├── data/
│   ├── raw/             # synthetic demonstration leaf images
│   ├── ground_truth/    # synthetic reference masks and expected counts
│   └── processed/       # exported result tables
│
├── notebooks/
│   ├── 01_generate_demo_images.ipynb
│   ├── 02_lesion_segmentation_workflow.ipynb
│   └── 03_summary_and_interpretation.ipynb
│
├── src/
│   ├── __init__.py
│   └── lesion_quantification.py
│
├── scripts/
│   ├── create_demo_data.py
│   └── run_all.py
│
└── figures/
```

## Example outputs

### Synthetic demonstration leaves

![Synthetic leaf examples](figures/synthetic_leaf_examples.png)

These images provide four controlled examples with different lesion patterns. They are not experimental data; they are used to test and demonstrate the workflow.

### Workflow overview

![Workflow overview](figures/workflow_overview.png)

The workflow moves from the original image to leaf masking, lesion segmentation, object labelling, and annotated output.

### Lesion overlays

![Low lesion example](figures/lesion_overlay_leaf_01_low.png)

![Moderate lesion example](figures/lesion_overlay_leaf_02_moderate.png)

![High lesion example](figures/lesion_overlay_leaf_03_high.png)

![Clustered lesion example](figures/lesion_overlay_leaf_04_clustered.png)

The red outlines show the regions detected as lesion-like objects. These overlays are important because the numerical results should only be interpreted after checking whether the segmentation is visually reasonable.

### Lesion count summary

![Lesion count summary](figures/lesion_count_summary.png)

This figure compares the number of detected lesions across the synthetic examples.

### Severity summary

![Severity summary](figures/severity_summary.png)

Severity is summarised as the percentage of leaf area classified as lesion-like tissue.

### Lesion size distribution

![Lesion size distribution](figures/lesion_size_distribution.png)

This plot shows how lesion areas vary across images. It is useful for checking whether the workflow detects many small artefacts or a smaller number of biologically meaningful lesion-like regions.

### Validation check

![Validation check](figures/validation_predicted_vs_expected.png)

Because the images are synthetic, expected lesion information is available. This plot compares the expected and detected lesion counts as a simple internal check. It is not a substitute for validation on real manually annotated images.

## How to run

Install the required packages:

```bash
pip install -r requirements.txt
```

Then run the full workflow:

```bash
python scripts/run_all.py
```

This regenerates the synthetic images, processes them, exports result tables, and saves the figures.

## Notes on interpretation

This project is a demonstration of an image-analysis workflow, not a validated diagnostic method.

Several points would matter in real bioassay images:

- lighting and background need to be controlled,
- lesions must be visually separable from shadows, dust, and mechanical damage,
- threshold values may need adjustment for each image set,
- manual annotations are needed for validation,
- lesion counts should be interpreted together with host plant, inoculation method, virus system, and time after inoculation.

Before using this type of workflow for real biological conclusions, I would first compare the automated lesion masks with manually annotated lesions from a subset of images.

## Why I made this project

My background is in plant health and experimental plant pathology, and I am trying to build stronger computational skills around biological datasets. I wanted this project to stay close to a real plant pathology assay instead of becoming a generic image-processing example.

The useful part for me was learning how to move from a visible plant response to a reproducible quantitative workflow, while keeping the biological and technical limitations clear.

## Possible extensions

Future versions could include:

- real local-lesion bioassay images,
- manual annotation and validation metrics,
- colour calibration with reference cards,
- machine-learning segmentation,
- comparison between treatments or virus dilutions,
- time-course lesion development,
- linking lesion counts with inoculum concentration.

# Official SlumDINO Code

[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Built with uv](https://img.shields.io/badge/built%20with-uv-6f42c1.svg)](https://github.com/astral-sh/uv)
[![DINOv3](https://img.shields.io/badge/backbone-DINOv3-orange.svg)](https://github.com/facebookresearch/dinov3)

This is the official code release for:

> **Do Satellite Foundation Models Encode Informal Settlements?  
> A Representation Audit of Frozen DINOv3 Features**

The repository contains the modular code used for the Mumbai informal-settlement
representation audit: DINOv3 feature extraction, tile-level weak-supervision
probes, hard-negative controls, sparse autoencoder (SAE) patch-token analysis,
UMAP/PCA diagnostics, ImageNet ResNet50 baselines, and bootstrap confidence
intervals.

Large data, cached features, model checkpoints, and generated outputs are
intentionally excluded from git. Upload this code directory to the server, add
the local data folders described below, and run the scripts from the project
root.

## Repository Layout

```text
.
├── Configs/
│   └── dinov3_sat_large.json
├── Rounds/
│   ├── configs/
│   │   ├── sae_mumbai.yaml
│   │   └── weak_supervision_mumbai.yaml
│   ├── run_sae.py
│   └── run_weak_supervision.py
├── scripts/
│   ├── run_dino_weak_supervision_mumbai.sh
│   ├── run_dino_hardnegatives.sh
│   ├── run_umap_mumbai.sh
│   ├── run_sae_train_val_mumbai.sh
│   ├── run_sae_tile_balanced_examples.sh
│   ├── run_resnet50_baseline_mumbai.sh
│   ├── run_resnet50_hardnegatives.sh
│   ├── run_bootstrap_ci.sh
│   └── run_official_pipeline_mumbai.sh
├── src/dino_slum_analysis/
├── pyproject.toml
└── LICENSE
```

## Expected Server-Side Data

Keep the following large folders local on the server. They are ignored by git.

```text
Dataset/
└── Mumbai_MD_2001/
    ├── dataset.csv
    ├── dataset.json
    ├── tiled_input/
    ├── tiled_labels/
    └── hard_negative_annotation/
        └── analysis/
            └── contrast_datasets/
                ├── slum_vs_non_urban/dataset.csv
                ├── slum_vs_all_built_up/dataset.csv
                ├── slum_vs_dense_formal/dataset.csv
                └── slum_vs_built_up_other/dataset.csv

Code_RAs/
└── Yuting/
    └── Output/
        └── features/              # cached DINOv3 .pt feature maps

Configs/
└── dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

dinov3/                            # external DINOv3 checkout
```

If you only want to reproduce the DINOv3 probe, SAE, and UMAP experiments from
cached features, you do not need to rerun DINOv3 feature extraction. The minimum
required local data are:

```text
Dataset/Mumbai_MD_2001/dataset.csv
Dataset/Mumbai_MD_2001/dataset.json
Dataset/Mumbai_MD_2001/tiled_labels/
Code_RAs/Yuting/Output/features/
```

Hard-negative experiments additionally require the four contrast-specific
`dataset.csv` files under `hard_negative_annotation/analysis/contrast_datasets/`.
The ResNet50 baseline additionally requires the original RGB tiles under
`Dataset/Mumbai_MD_2001/tiled_input/`.

## Installation with uv

From the project root on the server:

```bash
uv venv --python 3.10
source .venv/bin/activate
```

Install PyTorch for your CUDA setup first if needed. For example, on a CUDA
12.1-compatible server:

```bash
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then install this package:

```bash
uv pip install -e .
```

If the server already has a working environment with PyTorch, activating that
environment and running `uv pip install -e .` is enough.
No `uv.lock` is included because the correct PyTorch build depends on the
server CUDA driver; generating a lock file after choosing the server wheel is
fine.

## Quick Smoke Tests

These checks do not train a full model. They verify that imports, config
resolution, and cached feature paths are working.

```bash
PYTHON_BIN=.venv/bin/python DRY_RUN=1 ./scripts/run_dino_weak_supervision_mumbai.sh

PYTHONPATH="$PWD:$PWD/src" .venv/bin/python -m Rounds.run_sae \
  --config Rounds/configs/sae_mumbai.yaml \
  --feature-dir Code_RAs/Yuting/Output/features \
  --output-dir Rounds/outputs/sae_smoke \
  --device cpu \
  --limit 20 \
  --epochs 1 \
  --latent-dim 512 \
  --set visualization.enabled=false
```

## Reproduce the Main Experiments

All commands below assume they are run from the project root after activating
the `uv` environment.

### 1. DINOv3 Feature Extraction

Skip this if `Code_RAs/Yuting/Output/features/` already contains cached `.pt`
feature maps.

```bash
PYTHON_BIN=.venv/bin/python DEVICE=cuda ./scripts/run_full_mumbai.sh
```

Useful controls:

```bash
LIMIT=100 BATCH_SIZE=16 PYTHON_BIN=.venv/bin/python ./scripts/run_full_mumbai.sh
```

### 2. Original Weak-Supervision Probe

```bash
PYTHON_BIN=.venv/bin/python ./scripts/run_dino_weak_supervision_mumbai.sh
```

Outputs:

```text
Rounds/outputs/weak_supervision_mumbai/
```

### 3. DINOv3 Hard-Negative Controls

```bash
PYTHON_BIN=.venv/bin/python ./scripts/run_dino_hardnegatives.sh
```

Outputs:

```text
Rounds/outputs/hard_negatives/
```

### 4. UMAP/PCA Diagnostics

```bash
PYTHON_BIN=.venv/bin/python ./scripts/run_umap_mumbai.sh
```

Outputs:

```text
Code_RAs/Yuting/Output_UMAP/umap/
├── tile_level_umap.png
├── patch_level_umap.png
├── pca_vs_umap_tile.png
└── umap_metrics.csv
```

For a lighter patch-level run:

```bash
MAX_TOTAL_PATCHES=10000 MAX_PATCHES_PER_TILE=32 \
PYTHON_BIN=.venv/bin/python ./scripts/run_umap_mumbai.sh
```

### 5. Patch-Level SAE

The paper-style SAE run trains on train tiles and evaluates against validation
slum masks. Masks are not used for SAE training.

```bash
PYTHON_BIN=.venv/bin/python DEVICE=cuda ./scripts/run_sae_train_val_mumbai.sh
```

Outputs:

```text
Rounds/outputs/sae_mumbai_train_val/
```

Generate tile-balanced top examples after the SAE run:

```bash
PYTHON_BIN=.venv/bin/python DEVICE=cuda ./scripts/run_sae_tile_balanced_examples.sh
```

### 6. ImageNet ResNet50 Baseline

```bash
PYTHON_BIN=.venv/bin/python DEVICE=cuda ./scripts/run_resnet50_baseline_mumbai.sh
PYTHON_BIN=.venv/bin/python ./scripts/run_resnet50_hardnegatives.sh
```

Outputs:

```text
Code_RAs/Yuting/Output_resnet50_imagenet/features/
Rounds/outputs/baselines/resnet50_imagenet/
```

### 7. Summary Tables and Bootstrap Confidence Intervals

After DINOv3 and ResNet50 probes have finished:

```bash
PYTHONPATH="$PWD:$PWD/src" .venv/bin/python scripts/summarize_baseline_comparison.py
PYTHON_BIN=.venv/bin/python ./scripts/run_bootstrap_ci.sh
```

Outputs:

```text
Rounds/outputs/baselines/dino_vs_resnet50_comparison.csv
Rounds/outputs/baselines/bootstrap_ci_summary.csv
Rounds/outputs/baselines/bootstrap_ci_summary_wide.csv
```

## One-Command Pipeline

If cached DINOv3 features already exist, this runs the main official analysis
without re-extracting DINO features:

```bash
PYTHON_BIN=.venv/bin/python ./scripts/run_official_pipeline_mumbai.sh
```

To include DINOv3 feature extraction:

```bash
RUN_FEATURE_EXTRACTION=1 PYTHON_BIN=.venv/bin/python ./scripts/run_official_pipeline_mumbai.sh
```

To run only selected stages, set the stage flags:

```bash
RUN_DINO_WEAK=1 \
RUN_DINO_HARDNEG=1 \
RUN_UMAP=0 \
RUN_SAE=0 \
RUN_SAE_TILE_BALANCED=0 \
RUN_RESNET=0 \
RUN_RESNET_HARDNEG=0 \
RUN_SUMMARY=0 \
RUN_BOOTSTRAP=0 \
PYTHON_BIN=.venv/bin/python ./scripts/run_official_pipeline_mumbai.sh
```

## Notes

- The DINOv3 encoder and ResNet50 baseline are frozen in all probe experiments.
- Fisher channel selection is computed only on the training split.
- The probe is a 20-dimensional logistic linear classifier trained on selected
  pooled channels.
- SAE latents are trained without masks; masks are used only for post-hoc
  validation and visualization.
- The project is released under the MIT License.

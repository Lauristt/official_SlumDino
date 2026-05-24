# Rounds

This folder contains round-based weak-supervision experiments. The first round
tests whether a small amount of supervision can reveal a slum-discriminative
subspace in frozen DINOv3 features.

The labels here are image/tile-level bag labels: a tile either contains slum or
does not. The default spatial aggregation is therefore `topk_mean`, a simple
MIL-style statistic that keeps each channel's strongest patch activations rather
than averaging over all H x W patches.

## Round 1: filter selection + top-k probe

Run from the project root after installing the package:

```bash
python -m pip install -e .
python -m Rounds.run_weak_supervision \
  --config Rounds/configs/weak_supervision_mumbai.yaml
```

Small dev run:

```bash
python -m Rounds.run_weak_supervision \
  --config Rounds/configs/weak_supervision_mumbai.yaml \
  --limit 80 \
  --layers final \
  --top-k 20 \
  --epochs 5
```

GPU filter/probe run:

```bash
python -m Rounds.run_weak_supervision \
  --config Rounds/configs/weak_supervision_mumbai.yaml \
  --filter-backend gpu \
  --probe-backend gpu
```

Layer-wise feature files are expected to follow the suffix convention created by
`dino-extract-features`, for example:

- `12800_0.pt` for final features.
- `12800_0_layer06.pt` for layer 6 features.
- `12800_0_layer12.pt` for layer 12 features.

The round can use only the final cached layer now, and will automatically work
with more layers after you upload/extract them on the GPU server.

## Baseline: ImageNet ResNet50 frozen features

The weak-supervision round is model-agnostic as long as the feature directory
contains one `[C, H, W]` tensor per tile named by tile stem. To compare against a
generic supervised ImageNet representation, first extract ResNet50 feature maps:

```bash
PYTHON_BIN=.venv_sae/bin/python DEVICE=cuda ./scripts/run_resnet50_baseline_mumbai.sh
```

Then run the same hard-negative contrasts:

```bash
PYTHON_BIN=.venv_sae/bin/python ./scripts/run_resnet50_hardnegatives.sh
```

The ResNet50 features are written under
`Code_RAs/Yuting/Output_resnet50_imagenet/features`, and the probe outputs are
written under `Rounds/outputs/baselines/resnet50_imagenet/`.

After rerunning the probes with the current code, each contrast also writes
`final/probe_predictions.csv`. Use those validation predictions to compute
bootstrap confidence intervals:

```bash
PYTHONPATH="$PWD:$PWD/src" .venv_sae/bin/python scripts/bootstrap_probe_ci.py
```

The script writes long and wide CI tables under `Rounds/outputs/baselines/`.

## Round 2: patch-level SAE on DINO tokens

The SAE round trains an unsupervised sparse autoencoder on DINO patch-token
activations:

```text
[1024, 32, 32] feature map -> 1024 patch tokens, each 1024-dim
```

Masks are not used to train the SAE. After training, the round evaluates each
SAE latent against the downsampled 32 x 32 slum mask and reports patch-level
enrichment, AUROC/AP, and correlation with slum coverage.

Run:

```bash
PYTHONPATH="$PWD:$PWD/src" python -m Rounds.run_sae \
  --config Rounds/configs/sae_mumbai.yaml \
  --feature-dir Code_RAs/Yuting/Output \
  --device cuda
```

Switch layers without changing code:

```bash
PYTHONPATH="$PWD:$PWD/src" python -m Rounds.run_sae \
  --config Rounds/configs/sae_mumbai.yaml \
  --feature-dir Code_RAs/Yuting/Output \
  --layers final,layer06,layer12,layer18,layer23 \
  --device cuda
```

Enable the optional tile-level probe on SAE latents:

```bash
PYTHONPATH="$PWD:$PWD/src" python -m Rounds.run_sae \
  --config Rounds/configs/sae_mumbai.yaml \
  --feature-dir Code_RAs/Yuting/Output \
  --device cuda \
  --enable-probe
```

After an SAE run, create tile-balanced visual examples for audit:

```bash
PYTHONPATH="$PWD:$PWD/src" python -m dino_slum_analysis.sae_tile_balanced_examples \
  --sae-dir Rounds/outputs/sae_mumbai_train_val/final \
  --device cuda \
  --splits val \
  --examples-per-latent 20
```

This is separate from the original `top_examples/` output. For each latent, it
first keeps only one strongest patch per tile, then ranks those tile-level
candidates and writes `top_examples_tile_balanced/`.

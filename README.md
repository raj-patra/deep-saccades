# Do Transformers See Interfaces Like CNNs? — UI saliency on UEyes

A controlled comparison of CNN and Vision Transformer encoders for **predicting where people look on
user interfaces** (webpages, desktop apps, mobile apps, posters), using the UEyes eye-tracking dataset.

Four ImageNet-1k encoders — **ResNet-50, ConvNeXt-T** (CNNs) and **DeiT-S, Swin-T** (ViTs) — are each
attached to the *same* decoder and trained with the *same* data pipeline, loss, optimiser, schedule and
evaluation. Only the encoder changes, so differences in accuracy can be attributed to the architecture.

**Research questions**
1. **E1 — architecture:** with ImageNet pretraining and all training data, which encoder predicts UI saliency best?
2. **E2 — inductive bias vs pretraining:** how much does each family (ResNet-50 vs DeiT-S) depend on
   pretraining, with 25% and 100% of the training data?
3. **E3 — analysis:** per-UI-type accuracy, spatial biases (centre / top-left), agreement between models,
   and qualitative failure cases.

---

## Contents
- [Results at a glance](#results-at-a-glance)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Data preparation](#data-preparation)
- [Running the experiments](#running-the-experiments)
- [Reading the results](#reading-the-results)
- [Outputs and file formats](#outputs-and-file-formats)
- [Running on one machine or two](#running-on-one-machine-or-two)
- [Extending the project](#extending-the-project)
- [Tests and code quality](#tests-and-code-quality)
- [Known issues and lessons learned](#known-issues-and-lessons-learned)
- [Dataset attribution and references](#dataset-attribution-and-references)

---

## Results at a glance
Official UEyes test split (108 images), metrics at original image resolution, mean ± std over seeds.
KL lower is better; CC, SIM, NSS and AUC-Judd higher is better.

**E1 — pretrained encoders, 100% training data (3 seeds)**

| Encoder | KL ↓ | CC ↑ | SIM ↑ | NSS ↑ | AUC-Judd ↑ |
|---|---|---|---|---|---|
| ResNet-50 | 0.4448 ± 0.0044 | 0.7123 ± 0.0032 | 0.6554 ± 0.0012 | 1.308 ± 0.013 | 0.8029 ± 0.0005 |
| ConvNeXt-T | **0.4289 ± 0.0010** | 0.7230 ± 0.0012 | 0.6638 ± 0.0017 | 1.332 ± 0.004 | **0.8070 ± 0.0006** |
| DeiT-S | 0.4326 ± 0.0044 | 0.7199 ± 0.0016 | 0.6624 ± 0.0016 | 1.323 ± 0.004 | 0.8054 ± 0.0011 |
| Swin-T | 0.4307 ± 0.0057 | **0.7249 ± 0.0039** | **0.6669 ± 0.0011** | **1.333 ± 0.004** | 0.8066 ± 0.0009 |
| *Best baseline (per-category mean map)* | *0.7845* | *0.4471* | *0.5113* | *0.769* | *0.7156* |

- ResNet-50 is significantly worse than the other three on KL (paired bootstrap 95% CIs exclude 0).
  ConvNeXt-T, DeiT-S and Swin-T are statistically indistinguishable on every metric.

**E2 — pretraining gap (scratch − pretrained test KL, 2 seeds; positive = scratch is worse)**

| | 25% data (416 images) | 100% data (1,672 images) |
|---|---|---|
| ResNet-50 | +0.025 | +0.000 (no difference) |
| DeiT-S | +0.073 | +0.048 |

- The ViT depends on pretraining far more than the CNN at both data sizes (interaction significant).

**E3 — analysis highlights**
- UI type matters more than the encoder: test KL ≈ 0.29 (mobile), 0.38 (poster), 0.51 (web), 0.55 (desktop) for all encoders.
- All models reproduce the human layout bias but predict more diffuse maps and under-predict the top-left bias.
- Models agree with each other (CC 0.90–0.93) far more than with humans (≈ 0.72) and fail on the same images;
  architecture family (CNN vs ViT) does not organise the predictions.

These numbers come from our runs on two NVIDIA RTX PRO 2000 Blackwell (8 GB) laptop GPUs; re-running
reproduces them up to seed-level noise. The tables are means ± std over seeds of the test metrics each
run writes to `results/<run_id>/metrics.json`; the significance tests and E3 analyses were computed from
the per-image scores (`per_image.csv`) and predicted maps of those runs (see [Reading the results](#reading-the-results)).

---

## Method

**Data.** UEyes: 1,980 UI screenshots (495 per type) viewed by 62 participants. Target = the 7-second
(full viewing window) heatmap; binary fixation maps are used for NSS and AUC. Split: the official test
split (108 images, 27 per type) and a validation split of 200 images (50 per type) carved from the
official training set, leaving 1,672 training images (416 in the 25% subset, nested and stratified).

**Input / output.** Images are stretch-resized to **224 × 448** (H × W, 2:1, no padding), ImageNet-normalised.
The target heatmap is resized identically and normalised to sum to 1. Training augmentation: random
crop (scale 0.85–1.0, same box for image and target) and mild colour jitter; no horizontal flip
(UI layouts are not mirror-symmetric). The model outputs one logit per pixel; a spatial softmax turns
it into a probability map P.

**Model.** `encoder → 4 feature maps (strides 4, 8, 16, 32) → shared FPN decoder → 1-channel logits → ×4 upsample`.

| Part | Learned? | Notes |
|---|---|---|
| Encoder (timm) | yes (fine-tuned, or from scratch in E2) | ResNet-50 / ConvNeXt-T / Swin-T expose 4 stages; DeiT-S has a single stride-16 token grid |
| DeiT-S pyramid adapter | yes | ViTDet-style simple feature pyramid from blocks 3/6/9/12 (CLS token dropped, tokens reshaped to 14 × 28): 4× and 2× upsampling with transposed convs (+ GroupNorm, GELU), identity, 2× max-pool |
| FPN decoder | yes | 1×1 laterals to 128 ch, top-down merge, 3×3 conv + GroupNorm(32) + ReLU, fused and projected to 1 channel |
| Spatial softmax, resize to original resolution, metrics | no | post-processing |

GroupNorm (not BatchNorm) keeps the shared modules independent of the small micro-batch.

**Loss.** `L = KL(G ‖ P) + 0.5 · (1 − CC(P, G))`, computed in float32 at 224 × 448.

**Optimisation.** AdamW (weight decay 0.05, betas 0.9/0.999), gradient clipping 1.0, linear warmup for
3 epochs then cosine decay, max 60 epochs, early stopping on validation KL (patience 10).
Pretrained runs use the tuned LR for the encoder and 10× that LR for the adapter/decoder; scratch runs
use one LR for everything. Effective batch 16 = micro-batch 8 × 2 gradient-accumulation steps.
Mixed precision (fp16 autocast + GradScaler).

**Learning rates** (best validation KL from a 3-value grid per encoder/initialisation, `configs/tuned_lr.yaml`):

| | ResNet-50 | ConvNeXt-T | DeiT-S | Swin-T |
|---|---|---|---|---|
| pretrained (in1k) | 2e-4 | 2e-4 | 5e-5 | 1e-4 |
| scratch | 1e-3 | — | 2e-4 | — |

**Evaluation.** Predictions are bilinearly resized to each image's original resolution and renormalised;
KL, CC and SIM are computed against the original heatmap, NSS and AUC-Judd against the binary fixation
map (never resampled). Significance: paired tests over test images (seed-averaged) with 10,000-resample
bootstrap CIs, Wilcoxon signed-rank tests with Holm correction, and Cohen's d_z.

**Baselines (E0).** Uniform map, centre-bias Gaussian (σ chosen on validation KL) and the per-category mean
training heatmap.

---

## Repository structure
```
configs/
  base.yaml              shared training settings (loss, optimiser, schedule, batch, early stopping, AMP)
  data.yaml              dataset layout, input size, fixation threshold, augmentation
  backbones.yaml         timm weight tags, SHA256 hashes, feature indices, machine assignment
  experiments.yaml       run matrix: sanity, LR tuning grid, E1, E2
  tuned_lr.yaml          selected learning rates (output of the tuning stage)
  local.example.yaml     template for configs/local.yaml (machine-specific paths, git-ignored)
  experiment/            one generated YAML per run (make_experiment_configs.py)
splits/
  splits.json            train / val / test image IDs (fixed; do not regenerate)
  fractions.json         nested 25% / 100% training subsets
src/ueyes_bb/
  data/                  manifest, raw-map loading, splits, cache, dataset, joint transforms
  models/
    backbones.py         all encoder-specific code: timm encoders, DeiT pyramid adapter, Swin layout
    decoder.py           shared FPN decoder
    saliency_model.py    encoder + decoder, LR parameter groups, parameter counts
  losses.py              KL + CC training loss
  metrics.py             KL, CC, SIM, NSS, AUC-Judd (pure NumPy, original resolution)
  train.py               training loop: AMP, accumulation, warmup + cosine, early stopping, resume
  evaluate.py            evaluation at original resolution; writes metrics and per-image scores
  baselines.py           uniform / centre / per-category mean baselines
  tuning.py              helpers for the LR tuning stage
  utils/                 config loading, seeding, hardware info, data fingerprints, I/O
scripts/                 command-line entry points (see the workflow below)
tests/                   unit tests (CPU only, no data or weight downloads)
pyproject.toml           package metadata, ruff and pytest settings
requirements.lock        pinned dependencies
```
Created when you run the workflow (not part of the repository):
```
data/                    raw dataset, manifest and cache
weights_cache/           downloaded pretrained weights
outputs/<run_id>/        checkpoints and predicted maps (large)
results/
  <run_id>/              meta.json, metrics.json, per_image.csv, train_log.csv per run
  M1_e0_*/               E0 baselines (uniform, centre, per-category mean)
  hardware/              GPU / driver / power-limit record per machine (smoke_test.py)
reports/
  data_audit_stats.json  dataset audit (verify_data.py)
  baselines.md           E0 summary (run_baselines.py)
configs/local.yaml       machine-specific paths (git-ignored)
```

Docstrings and comments sometimes mention stage numbers (e.g. "5.6", "8.4"). They follow the order of
the workflow below: 0 setup and GPU check · 1 data audit · 2 data pipeline · 3 metrics and E0 baselines ·
4 model · 5 training, sanity and LR tuning · 6 E1 · 7 E2 · 8 analysis.

---

## Requirements
- Python 3.13 (3.10+ should work), Windows or Linux.
- An NVIDIA GPU with ≥ 8 GB memory. Peak training memory was 1.4–1.9 GB at micro-batch 8, so smaller GPUs
  are likely fine. The pinned PyTorch is the CUDA 13.0 build (`2.14.0+cu130`), needed for Blackwell
  (sm_120) GPUs; on other GPUs a standard CUDA build of the same PyTorch version works.
- About 15 GB of disk for the dataset archive and extracted data, plus ~1 GB for the cache.
- Training time on an 8 GB laptop GPU: ~0.4–0.65 h per pretrained run, up to ~1.4 h per scratch run on 100% data.
  The full study (18 tuning + 12 E1 + 12 E2 runs) is roughly 25–30 GPU-hours.

## Setup
```powershell
git clone https://github.gatech.edu/rpatra7/cs7643-project-deepsaccades.git
cd cs7643-project-deepsaccades
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe -r requirements.lock `
    --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
.venv\Scripts\activate
Copy-Item configs\local.example.yaml configs\local.yaml
pre-commit install          # optional: ruff and large-file checks on commit
```
On Linux use `.venv/bin/python` and `source .venv/bin/activate`. Behind a corporate proxy, add
`--system-certs` to the `uv` commands. With plain pip: `pip install -r requirements.lock
--index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple` then `pip install -e . --no-deps`.

Edit `configs/local.yaml`: `machine_id` and the paths (relative paths are resolved from the repository root).
If the repository sits in a synced folder (OneDrive, Dropbox), set `output_root` to a non-synced path such
as `C:/ueyes/outputs`: sync clients lock checkpoint files while uploading, which can make saves fail.

## Data preparation
1. Download `UEyes_dataset.zip` from Zenodo record 8010312 (https://zenodo.org/records/8010312,
   MD5 `c2d53e6af0a47e1f459416d6839ec2c1`) and extract it so that `data/raw/ueyes/images/`,
   `data/raw/ueyes/saliency_maps/` and `data/raw/ueyes/image_types.csv` exist (or point `data_root` elsewhere).
2. Build the derived data:
```powershell
python scripts/verify_data.py        # audit counts, sizes, value ranges -> reports/data_audit_stats.json
python scripts/build_manifest.py     # -> data/processed/manifest.csv
python scripts/build_cache.py        # -> data/processed/cache/ueyes_224x448.pt (~1 GB, images uint8, maps fp16)
python scripts/fingerprint_data.py   # hashes of raw data, splits and cache (compare across machines)
```
`splits/splits.json` and `splits/fractions.json` are part of the repository and define every experiment;
keep them fixed so results stay comparable (`scripts/make_splits.py` shows how they were made).

Fixation maps stored as JPEG contain compression noise; a pixel counts as a fixation if its value is
> 127 (`data.yaml: fixation_threshold`). The original maps are 0/255; re-encoding the clean PNG maps as
JPEG showed that any threshold from 64 to 191 recovers them exactly.

## Running the experiments
**1. Weights and GPU check**
```powershell
python scripts/download_weights.py   # timm ImageNet-1k weights into weights_root; SHA256 must match backbones.yaml
python scripts/smoke_test.py         # hardware record, backbone shape contracts, memory and speed probe; exit code 0 = all checks pass
python scripts/overfit_check.py --backbone resnet50   # optional: the model can overfit 16 images
```

**2. Baselines (E0)**
```powershell
python scripts/run_baselines.py      # -> results/M1_e0_{uniform,centre,catmean}/, reports/baselines.md
```
Runs on CPU from the cache; it expects `machine_id: M1`. The centre-bias σ is chosen on validation KL.

**3. Sanity run and learning-rate tuning** (validation only; the test set is never used for choices)
```powershell
python scripts/make_experiment_configs.py --stage sanity
python scripts/run_sweep.py --exp sanity                 # 5-epoch runs; compare across machines
python scripts/make_experiment_configs.py --stage tune
python scripts/run_sweep.py --exp tune                   # 3 LRs x 6 (encoder, init) pairs, 20 epochs, seed 0
python scripts/select_tuned_lr.py                        # table of best val KL per LR
python scripts/select_tuned_lr.py --write                # -> configs/tuned_lr.yaml
```
`configs/tuned_lr.yaml` already contains our selected values, so you can skip tuning and go straight to step 4.

**4. Final experiments**
```powershell
python scripts/make_experiment_configs.py --stage final  # E1 + E2 configs from experiments.yaml and tuned_lr.yaml
python scripts/run_sweep.py --exp e1                     # 4 encoders x 3 seeds
python scripts/run_sweep.py --exp e2                     # (ResNet-50, DeiT-S) x {scratch 25%, scratch 100%, in1k 25%} x 2 seeds
```
`run_sweep.py` trains and then evaluates every config of this machine whose ID starts with the given
experiment; it resumes interrupted runs from `outputs/<run_id>/last.pt` and skips finished runs (those with
`results/<run_id>/metrics.json`). Use `--dry-run` to list what would run. The E2 in1k/100% condition reuses
E1 seeds 0 and 1.

> **Re-running a finished run:** `run_sweep.py` skips any run that already has
> `results/<run_id>/metrics.json`. Delete `results/<run_id>/` (and `outputs/<run_id>/` to start from
> scratch rather than resume) before running it again, or give new runs a new experiment name.

A single run by hand:
```powershell
python -m ueyes_bb.train --config configs/experiment/<run_id>.yaml        # add --no-resume to start over
python -m ueyes_bb.evaluate --config configs/experiment/<run_id>.yaml --splits val test
```
Re-running `ueyes_bb.evaluate` on a finished run re-scores it from `best.pt` and replaces only the
evaluated splits in its results (useful after changing metric code).

## Reading the results
Each finished run leaves four small files in `results/<run_id>/` (formats below). The numbers in
[Results at a glance](#results-at-a-glance) were produced from them as follows:
- **Tables:** for each condition, take `metrics.json → test → overall` of every seed and report mean ± std
  over seeds (E1: 3 seeds; E2: 2 seeds, with in1k/100% taken from E1 seeds 0 and 1).
- **Per-category results:** the same, using `metrics.json → test → per_category`.
- **Significance tests:** average `per_image.csv` scores over seeds per image, take the per-image difference
  between two conditions, and compute a 10,000-resample bootstrap CI of the mean difference, a Wilcoxon
  signed-rank test (Holm-corrected) and Cohen's d_z. A CI containing 0 is inconclusive.
- **Training behaviour:** `train_log.csv` (train vs validation KL per epoch, best epoch in `meta.json`).
- **Spatial bias and model agreement:** computed from the predicted maps in `outputs/<run_id>/pred_test.npz`
  (mean map per category, CC between models' maps, quadrant mass, entropy).

## Outputs and file formats
Run ID: `{machine}_{exp}_{backbone}_{init}_f{fraction}_s{seed}`, e.g. `M1_e1_convnext_tiny_in1k_f100_s0`.

| Location | Contents |
|---|---|
| `outputs/<run_id>/` (local) | `config.yaml`, `last.pt` (resume state), `best.pt` (best val KL), `pred_val.npz`, `pred_test.npz` |
| `results/<run_id>/meta.json` | run settings and hyperparameters, git commit, GPU/driver/CUDA/power limit, versions, data fingerprint, peak memory, training time, best epoch |
| `results/<run_id>/train_log.csv` | per epoch: train loss/KL/CC, val KL/CC, best val KL, LR, epoch time, memory |
| `results/<run_id>/metrics.json` | overall and per-category metrics per evaluated split |
| `results/<run_id>/per_image.csv` | per-image metrics (split, image_id, category, kl, cc, sim, nss, auc_judd) |

`pred_<split>.npz` holds `image_ids (N,)` and `maps (N, 224, 448)` float16 probability maps (each sums to 1)
in `splits.json` order. Float16 rounds the smallest probabilities to zero, so recompute KL from the
checkpoint, not from these files; they are fine for map-level analyses such as mean maps or model agreement.

## Running on one machine or two
We split the work across two identical laptops: `configs/backbones.yaml` assigns each encoder a `machine`
(ResNet-50, ConvNeXt-T → M1; DeiT-S, Swin-T → M2) so that every within-encoder comparison runs on one GPU,
and training refuses to start on the wrong machine. Training speed is not compared across machines.

To run everything on **one** machine: set `machine` of every encoder in `configs/backbones.yaml` and
`sanity.machines` in `configs/experiments.yaml` to your `machine_id`, delete `configs/experiment/`, and
regenerate the configs with `make_experiment_configs.py`.

With two machines, keep `configs/base.yaml` (including `data_loader.num_workers`, which changes the
augmentation random draws), the splits and the library versions identical, and compare
`fingerprint_data.py` hashes and the sanity runs before the main experiments.

## Extending the project
- **New encoder:** add an entry to `configs/backbones.yaml` (timm tag, feature indices, machine), handle any
  layout specifics in `src/ueyes_bb/models/backbones.py` (it must return 4 NCHW maps at strides 4/8/16/32 with
  `.channels` and `.strides`; `tests/test_models.py` checks the contract), run `download_weights.py --write-hashes`,
  then add it to the tuning and E1 lists in `configs/experiments.yaml`.
- **New experiment:** add a section to `configs/experiments.yaml` and a generator in
  `scripts/make_experiment_configs.py`; runs are then picked up by `run_sweep.py --exp <name>`.
- **Different target duration (1 s / 3 s maps) or resolution:** `heatmap_dir`, `fixmap_dir`, `input_height`
  and `input_width` in `configs/data.yaml`, then rebuild the cache.
- **Ideas we did not get to:** parameter-efficient fine-tuning (e.g. LoRA on DeiT-S attention) vs linear
  probing; aspect-ratio-preserving inputs (letterboxing or tiling) instead of stretching, which distorts
  portrait mobile and poster UIs; training at 1 s / 3 s durations; attention-rollout vs Grad-CAM comparisons.

## Tests and code quality
```powershell
pytest -q                            # CPU only, no dataset or weight downloads
ruff check . ; ruff format --check .
```
Tests cover dataset alignment and normalisation, split leakage and nesting, metrics and loss terms,
backbone shape contracts for all four encoders, decoder shapes, gradient checkpointing and gradient
accumulation equivalence, LR schedule and early stopping, seeding and RNG state for resume, checkpoint
writes under file locks.

## Known issues and lessons learned
- **Metric epsilon:** probability maps at original resolution are ~1e-6 per pixel, so an ε of 1e-7 in the
  metrics biased CC, NSS and KL. Metrics use machine epsilon (`configs/base.yaml: metrics.eps`); a
  regression test checks scale invariance on probability-scale inputs. The training loss keeps ε = 1e-7 at 224 × 448.
- **Small test set:** the official test split has only 108 images, so differences below ~0.01 KL are usually
  not significant; report CIs.
- **Stretch resizing** distorts portrait UIs (mobile ×3.6, poster ×2.2 horizontal stretch). Mobile and poster
  are nevertheless the easiest categories, so difficulty reflects UI type, but the two are confounded.
- **Windows file locks:** sync clients and antivirus can briefly lock checkpoint files; checkpoint writes retry
  and outputs should live outside synced folders.

## Dataset attribution and references
UEyes dataset by Jiang et al., licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
We resized and transformed the images and maps; the dataset is not redistributed in this repository.
- Y. Jiang, L. A. Leiva, H. Rezazadegan Tavakoli, P. R. B. Houssel, J. Kylmälä, A. Oulasvirta.
  *UEyes: Understanding Visual Saliency across User Interface Types.* CHI 2023. DOI 10.1145/3544548.3581096.
  Dataset: Zenodo record 8010312, DOI 10.5281/zenodo.8010312.
- Author code (reference only, not copied): https://github.com/YueJiang-nj/UEyes-CHI2023
- Encoders and pretrained weights: timm (R. Wightman, https://github.com/huggingface/pytorch-image-models);
  ResNet (He et al., CVPR 2016), ConvNeXt (Liu et al., CVPR 2022), DeiT (Touvron et al., ICML 2021),
  Swin Transformer (Liu et al., ICCV 2021); ViTDet simple feature pyramid (Li et al., ECCV 2022);
  FPN (Lin et al., CVPR 2017).
- Saliency metrics: Bylinskii et al., *What do different evaluation metrics tell us about saliency models?*, TPAMI 2019.

Code licence: see `LICENSE`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.svg">
    <img src="assets/logo.svg" alt="SPACE-SET" width="440">
  </picture>
</p>

<div align="center">
<h2>SPACE-SET: Staged Pixel-Space Adaptation of Conditioning and EO Generation for Low-Step SAR-to-EO Translation</h2>
<div>
    <a href="https://eunoiahyunseo.github.io/" target="_blank">Hyunseo Lee</a>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href="https://jeonghyeokdo.github.io/" target="_blank">Jeonghyeok Do</a><sup>†</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href="https://scholar.google.com/citations?user=bGXte_4AAAAJ" target="_blank">Munchurl Kim</a><sup>†</sup>
</div>
<div>
    Korea Advanced Institute of Science and Technology (KAIST), South Korea
</div>
<div>
    <sup>†</sup>Corresponding authors
</div>
<div>
    <h4 align="center">
        <a href="https://kaist-viclab.github.io/SPACE-SET_site/" target="_blank"><img alt="Project Page" src="https://img.shields.io/badge/%F0%9F%8F%A0-Project%20Page-blue"></a>
        <a href="https://arxiv.org/abs/2611.38782" target="_blank"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2611.38782-b31b1b.svg"></a>
        <a href="#-citation"><img alt="BibTeX" src="https://img.shields.io/badge/BibTeX-Citation-blue"></a>
        <a href="https://huggingface.co/hyunseoAsDf/SPACE-SET" target="_blank"><img alt="Hugging Face" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-SPACE--SET-yellow"></a>
        <a href="https://github.com/KAIST-VICLab/SPACE-SET"><img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/KAIST-VICLab/SPACE-SET"></a>
    </h4>
</div>
</div>

---

<div align="center">
    <h4>
        This repository is the official implementation of "SPACE-SET: Staged Pixel-Space Adaptation of Conditioning and EO Generation for Low-Step SAR-to-EO Translation".
    </h4>
</div>

## 📧 News
- **Nov 2026:** Training code is released for QXS-SAROPT, SAR2Opt, SAR-EO and SpaceNet6. Results and checkpoints currently cover QXS-SAROPT and SAR2Opt. Checkpoints trained on SAR-EO and SpaceNet6 will be released on [Hugging Face](https://huggingface.co/hyunseoAsDf/SPACE-SET).
- **Nov 2026:** This repository is created.

## 📖 Abstract
Latent generative models have shown promise in SAR-to-Electro-Optical Translation (SET), but their reliance on variational autoencoders (VAEs) can limit fine-grained fidelity and low-step inference efficiency. Recent advances in pixel-space diffusion, particularly direct clean-image prediction from noisy pixels, have renewed interest in VAE-free generation and motivated adapting pretrained latent generators. We introduce **SPACE-SET** (**S**taged **P**ixel-Space **A**daptation of **C**onditioning and **E**O Generation for **S**AR-to-**E**O **T**ranslation), a staged framework that converts a pretrained latent generator into a VAE-free pixel-space model. To avoid disrupting pretrained representations through simultaneous modality conversion, EO Pixel Transfer (EPT) first adapts the EO generation pathway to pixel space while preserving the pretrained SAR conditioning pathway. SAR Pixel Adaptation (SPA) then converts the SAR conditioning pathway and jointly adapts the generator using pixel-wise uncertainty flow matching (PUFM) and Context-Preserving Distillation (CPD) from the EPT teacher. Both phases share a three-stage curriculum progressing from flow learning and representation alignment to perceptual and adversarial supervision. Low-Step Flow Adaptation (LFA) then separately fine-tunes one- and two-step generators from the SPA model under teacher guidance. Extensive experiments show that our two-step generator leads on four of five quality metrics on QXS-SAROPT, while our one-step generator maintains competitive translation quality with 76.07× faster inference than a state-of-the-art SET baseline.

## 📊 Results

### Qualitative Comparison
<div align="center">
    <img src="assets/qualitative.jpg" alt="Qualitative comparison on SAR2Opt and QXS-SAROPT" width="100%">
</div>
<p align="center"><em><b>Qualitative comparison on SAR2Opt (top) and QXS-SAROPT (bottom).</b> SAR2Opt shows zoomed-in comparisons, while QXS-SAROPT shows full-image results. SPACE-SET uses two-step inference.</em></p>

### Quantitative Comparison
On QXS-SAROPT, the two-step model leads on four of five quality metrics with 2 network evaluations instead of ReFlowSET's 100. On SAR2Opt, both low-step models improve on ReFlowSET in every metric except FID. The one-step model runs 76.07× faster than ReFlowSET, measured on SAR2Opt at 512 × 512.

**Bold** and <ins>underlined</ins> values indicate the best and second-best results.

<p align="center"><em><b>Table 1: SAR-to-EO translation quality and inference efficiency on QXS-SAROPT and SAR2Opt.</b> Inference efficiency is measured on SAR2Opt, with speedup relative to ReFlowSET, while GAN-based methods are reported for completeness but excluded from efficiency comparisons. † denotes intermediate conversion checkpoints preceding the final LFA models.</em></p>
<div align="center">
    <img src="assets/table1.png" alt="Table 1: SAR-to-EO translation quality and inference efficiency on QXS-SAROPT and SAR2Opt" width="100%">
</div>
<br>

**Please visit our [project page](https://kaist-viclab.github.io/SPACE-SET_site/) for the interactive comparison and more results.**

## 🖼️ Method Overview

<div align="center">
    <img src="assets/framework.png" alt="Overview of the SPACE-SET framework" width="100%">
</div>
<p align="center"><em><b>Sequential conversion and low-step adaptation in SPACE-SET.</b> A shared three-stage curriculum supports EPT, which converts EO generation while retaining latent SAR conditioning, and SPA, which converts SAR conditioning through joint adaptation, PUFM, and Context-Preserving Distillation. LFA independently adapts one- and two-step generators with teacher guidance, using a connected Euler trajectory for two-step training.</em></p>

- **EO Pixel Transfer (EPT):** starting from pretrained ReFlowSET, the EO VAE encoder and decoder are replaced by a lightweight pixel adapter (EO-LPA) and a PiT pixel decoder, while the latent SAR conditioning pathway stays frozen.
- **SAR Pixel Adaptation (SPA):** the SAR VAE encoder is replaced by a SAR-LPA and the whole generator is adapted jointly with PUFM and CPD from the EPT teacher, leaving no VAE at inference.
- **Low-Step Flow Adaptation (LFA):** one- and two-step generators are fine-tuned separately from the SPA model, guided by the frozen four-step SPA teacher.

## 🚀 Code Release
- ✅ Training code for QXS-SAROPT and SAR2Opt (EPT, SPA, one- and two-step LFA)
- ✅ Training code for SAR-EO and SpaceNet6
- ✅ Checkpoints for [QXS-SAROPT](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt) and [SAR2Opt](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt)
- ⬜ Checkpoints for SAR-EO and SpaceNet6

## 🤗 Model Weights

The [Hugging Face model card](https://huggingface.co/hyunseoAsDf/SPACE-SET) lists the training steps and shows how to download and load the weights.

| Dataset | Checkpoints | Model folders |
|---|---|---|
| QXS-SAROPT | ✅ [Released](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt) | [EPT](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt/ept) · [SPA](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt/spa) · [LFA 1-step](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt/lfa-1step) · [LFA 2-step](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/qxs-saropt/lfa-2step) |
| SAR2Opt | ✅ [Released](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt) | [EPT](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt/ept) · [SPA](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt/spa) · [LFA 1-step](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt/lfa-1step) · [LFA 2-step](https://huggingface.co/hyunseoAsDf/SPACE-SET/tree/main/sar2opt/lfa-2step) |
| SAR-EO | 🔜 Coming soon | — |
| SpaceNet6 | 🔜 Coming soon | — |

Training does not use these checkpoints: every run starts from the upstream pretrained models listed under Training.

## ⚙️ Installation

```bash
git clone https://github.com/KAIST-VICLab/SPACE-SET.git
cd SPACE-SET
conda env create -f environment.yml
conda activate spaceset
```

The environment uses Python 3.11 and PyTorch 2.7.1 with CUDA 11.8 on Linux. All commands are run from the repository
root; `python train.py list` prints the available datasets and stages.

## 🗂️ Data Preparation

The main experiments use QXS-SAROPT and SAR2Opt; the repository also includes training for SAR-EO and SpaceNet6.
**[DATA.md](DATA.md)** gives the download link, directory layout and preparation commands of each dataset. In short:

```bash
export SPACESET_DATA="$PWD/data"     # one folder per dataset (QXSLAB_SAROPT/, SAR2OPT/, ...), laid out as in DATA.md
export SPACESET_RUNS="$PWD/runs"     # checkpoints and logs
mkdir -p "$SPACESET_DATA" "$SPACESET_RUNS"
```

## 🏋️ Training

Each run uses two GPUs; the paper's models were trained on two 48 GB RTX A6000 cards.

**Pretrained inputs.** Training starts from upstream models that are not redistributed here: the
[ReFlowSET](https://huggingface.co/JeonghyeokDo/ReFlowSET) weights, the gated
[DINOv3 ViT-L/16 SAT-493M](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) encoder and, for SAR-EO and
SpaceNet6, the gated [DINOv3 ViT-L/16 LVD-1689M](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
encoder. Request access to the DINOv3 models you need, log in with that Hugging Face account, and download the pinned
files for your dataset:

```bash
hf auth login
python scripts/prepare_weights.py --dataset qxs      # or sar2opt, sar2eo, spacenet6, all
```

The files are cached under `~/.cache/huggingface` and `~/.cache/torch`. To use other locations, set both
`SPACESET_HF_HOME` and `HF_HOME` to your Hugging Face cache and both `SPACESET_TORCH_HOME` and `TORCH_HOME` to your
Torch cache, in every shell that downloads, trains or evaluates.

**QXS-SAROPT and SAR2Opt.** `plan` needs no data or weights and prints the phases to run, `check` validates the data,
weights and inputs on CPU, and `train` runs all phases of one dataset:

```bash
python train.py plan  --dataset qxs
python train.py check --dataset qxs
python train.py train --dataset qxs --gpus 0,1
python train.py train --dataset sar2opt --gpus 0,1
```

`--gpus` takes two GPU indices and defaults to `CUDA_VISIBLE_DEVICES`, or to `0,1` when that is unset; `--data` and
`--runs` override `$SPACESET_DATA` and `$SPACESET_RUNS` for a single command.

| Phase | `--stage` | Updates | Result |
|---|---|---|---|
| EO Pixel Transfer (EPT) | `ept` | 0 → 60k | hybrid generator: pixel-space EO pathway, latent SAR conditioning |
| SAR Pixel Adaptation (SPA) | `spa` | 60k → 120k | VAE-free pixel-space generator |
| Low-Step Flow Adaptation (LFA) | `lfa1`, `lfa2` | 120k → 130k | one-step and two-step generators, each trained from the SPA checkpoint |

`--stage` runs one phase together with the phases it depends on; for example, `--stage lfa2` trains EPT, SPA and the
two-step LFA. Inside EPT and SPA, the curriculum Stages I to III of the paper take 20k updates each. Each optimizer
update uses 64 images on QXS-SAROPT and 16 on SAR2Opt. Every phase writes its final checkpoint to
`$SPACESET_RUNS/<dataset>/<stage>/milestones/checkpoint-<step>/`, so the two-step models are
`qxs/lfa2/milestones/checkpoint-130000/` and `sar2opt/lfa2/milestones/checkpoint-130000/`. A full training checkpoint
takes up to 9.4 GiB and each phase keeps several (a milestone every 10,000 updates plus the latest and best states), so
allow about 250 GiB under `$SPACESET_RUNS` for all phases of one dataset.

Repeating a command verifies and reuses the completed phases, as long as the repository, data, cache and runs locations
are unchanged. If training stops inside a phase, move that phase's directory aside and repeat the command: SPA and LFA
restart from their parent checkpoint, EPT from the upstream weights. Progress is printed in the terminal and written as
TensorBoard events (`tensorboard --logdir "$SPACESET_RUNS"`).

**SAR-EO and SpaceNet6.** These datasets first train a ReFlowSET baseline from scratch for 40,000 updates
(`--stage latent`), keeping the pretrained VAE frozen, and then run EPT, SPA and the two-step LFA to 130,000 updates
with 64 images per optimizer update. Prepare the data as in [DATA.md](DATA.md), and run SpaceNet6 commands inside the
`.venv-geoset` environment created there:

```bash
python train.py train --dataset sar2eo --gpus 0,1
python train.py train --dataset spacenet6 --gpus 0,1
```

Here `--stage` runs only the selected stage, which needs the completed checkpoint of its predecessor in the same run
directory. A run that was interrupted or already holds output continues from its latest training state, with the same
data and run directory, by adding `--run-dir "$SPACESET_RUNS/<dataset>" --resume`. The `latent` stage reports progress
in the terminal only; TensorBoard events start with EPT. The two-step models are written to
`sar2eo/two_step/checkpoint-130000/` and `spacenet6/space_set/full/milestones/checkpoint-130000/`.

## 📏 Evaluation

**QXS-SAROPT and SAR2Opt.** Evaluation is part of training; the repository has no separate inference script. Every
phase is validated on the full test split (3,999 and 627 pairs): FID, DISTS, LPIPS, SSIM and PSNR are written to
TensorBoard under `validation/` and to the `*_val_log.txt` file of the phase directory, and the generated images to
`reflow_pixel_results/`. For the two-step LFA, `validation/` applies guidance at the last step (3 network evaluations)
and `validation_cfg1/` holds the guidance-free setting of the paper (2 network evaluations).

**SpaceNet6.** Training follows the [GeoSET](https://github.com/KAIST-VICLab/GeoSET) protocol: a full run scores its
ReFlowSET, EPT, SPA and LFA checkpoints on all 495 test pairs and writes FID, DISTS, KID, DINO, LPIPS, SSIM and PSNR to
`spacenet6/evaluation/{reflowset,ept,spa,lfa}/metrics.json` under the runs root. To score an experiment that is already
trained, run this inside the `.venv-geoset` environment from [DATA.md](DATA.md#spacenet6):

```bash
python engine/datasets/spacenet6/run.py eval --stage all \
  --data "$SPACESET_DATA/GeoSET/spacenet6" --run-dir "$SPACESET_RUNS/spacenet6" --gpus 0,1
```

**SAR-EO.** Training monitors 256 training pairs; the test split is not scored.

## 📁 Repository Structure

```text
SPACE-SET/
├── train.py                 entry point: list, plan, check, train
├── spaceset/                command-line interface, stage order and checkpoint hand-off
├── experiments/main.json    the eight main recipes: {qxs, sar2opt} × {EPT, SPA, LFA 1-step, LFA 2-step}
├── engine/
│   ├── common/              models, objectives, trainers, launchers, data feeders and configs
│   ├── variants/            dataset-specific overrides of common/ (qxs, sar2opt_ept, sar2opt_adaptation)
│   ├── datasets/            SAR-EO and SpaceNet6 pipelines, ReFlowSET latent trainer
│   └── ReFlowSET/           ReFlowSET backbone, notices and the frozen split lists
├── scripts/                 prepare_weights.py (upstream weights), check_stage.py (CPU input checks)
├── tests/                   tests of the command-line interface, recipes and data feeders
├── DATA.md                  datasets: download, directory layout, preparation
├── paths.example.json       default data, run and cache locations (override with the SPACESET_* variables)
└── environment.yml, requirements.txt, requirements-paper-metrics.txt
```

## 📑 Citation
If you find SPACE-SET useful, please consider citing:
```BibTeX
@misc{lee2026spaceset,
  title={SPACE-SET: Staged Pixel-Space Adaptation of Conditioning and EO Generation for Low-Step SAR-to-EO Translation},
  author={Lee, Hyunseo and Do, Jeonghyeok and Kim, Munchurl},
  year={2026},
  eprint={2611.38782},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2611.38782}
}
```

## 📜 License

The code is released under the [MIT License](LICENSE). Two parts carry their own terms: the bundled ReFlowSET sources
are under the [Apache License 2.0](engine/ReFlowSET/LICENSE) ([notice](engine/ReFlowSET/NOTICE)), and the PiT decoder
is adapted from PixelDiT under the [NVIDIA Source Code License (NSCLv1)](engine/common/third_party/PixelDiT_LICENSE)
([notice](engine/common/third_party/PixelDiT_NOTICE.md)), which limits that code to non-commercial research or
evaluation use. The upstream weights and the datasets are not redistributed here; each is subject to the terms of its
provider, including [CC BY-NC 4.0](engine/ReFlowSET/LICENSE-WEIGHTS.md) for the ReFlowSET weights and the DINOv3
License for DINOv3.

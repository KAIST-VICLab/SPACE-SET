# SPACE-SET

**Staged Pixel-Space Adaptation of Conditioning and EO Generation for Low-Step SAR-to-EO Translation**

Train SPACE-SET on paired synthetic aperture radar (SAR) and optical (EO) images. You can run any one of the four datasets independently. You supply the imagery and download the upstream model weights. The training stages produce their own SPACE-SET checkpoints.

| Dataset | CLI name | Train / test pairs | What the full run trains |
|---|---|---:|---|
| QXS-SAROPT | `qxs` | 16,001 / 3,999 | EPT → SPA → both one- and two-step LFA |
| SAR2Opt | `sar2opt` | 1,450 / 627 | EPT → SPA → both one- and two-step LFA |
| SAR-EO | `sar2eo` | 68,151 / 21,260 | ReFlowSET → EPT → SPA → two-step LFA |
| SpaceNet6 (GeoSET 256 px) | `spacenet6` | 2,558 / 495 | ReFlowSET → EPT → SPA → two-step LFA, then GeoSET evaluation |

## 1. Install and preview a run

Use Linux, Git, Conda and a CUDA-capable NVIDIA driver. Each training run uses two GPUs. The reference machines use two 48 GB RTX A6000 cards. The environment file selects Python 3.11 and installs PyTorch 2.7.1 with CUDA 11.8 and torchvision 0.22.1.

```bash
git clone https://github.com/eunoiahyunseo/SPACE-SET.git
cd SPACE-SET
conda env create -f environment.yml
conda activate spaceset
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
python train.py list
python train.py plan --dataset qxs --stage lfa2
```

Run the remaining commands from this directory in Bash. `plan` works before downloading images or weights. For the QXS example it should show the EPT 60,000, SPA 120,000 and LFA 130,000 milestones.

Choose storage with room for the images and multiple training checkpoints. A single QXS EPT checkpoint takes about 8.5 GiB and a SPA or LFA checkpoint about 9.4 GiB. These examples use the following locations. Change the two paths here if your data and outputs live on another disk.

```bash
export SPACESET_DATA="$PWD/data"
export SPACESET_RUNS="$PWD/runs"
mkdir -p "$SPACESET_DATA" "$SPACESET_RUNS"
```

## 2. Prepare the dataset you want to train

### QXS-SAROPT and SAR2Opt

For QXS-SAROPT, request the dataset from the authors and extract its two image folders under `QXSLAB_SAROPT`. For SAR2Opt, download the dataset archive from the authors' Google Drive or Baidu link and place its four folders under `SAR2OPT`. Keep the original filenames and image dimensions. The corresponding split lists are bundled in this repository. [QXS-SAROPT download page](https://github.com/yaoxu008/QXS-SAROPT) · [SAR2Opt download page](https://github.com/MarsZhaoYT/SAR2Opt-Heterogeneous-Dataset) · [Bundled split lists](engine/ReFlowSET/splits)

```text
$SPACESET_DATA/
  QXSLAB_SAROPT/
    opt_256_oc_0.2/1.png
    sar_256_oc_0.2/1.png
  SAR2OPT/
    trainA/       # SAR training JPEGs
    trainB/       # matching EO training JPEGs
    testA/        # SAR test JPEGs
    testB/        # matching EO test JPEGs
```

### SAR-EO

Download the seven E3Diff volumes, `SAR-EO.part1.rar` through `SAR-EO.part7.rar`, into the same folder. Install `unrar` or a 7-Zip build that can extract RAR5. Replace the example archive path below with the first volume on your machine. [E3Diff dataset release](https://github.com/DeepSARRS/E3Diff) · [GeoSET split protocol](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#sar2eo)

```bash
python engine/datasets/sareo/prepare_sar2eo.py \
  --data-root "$SPACESET_DATA/sar2eo" --fetch-splits \
  --archive /path/to/downloads/SAR-EO.part1.rar
```

If you already extracted the images, put `SAR-EO/` inside `$SPACESET_DATA/sar2eo/` and run the same command without `--archive` or its argument. The helper verifies the image contents and writes the split files under `splits/`. The folder named `validation` supplies the 21,260 test pairs. GeoSET also defines a 4,000-pair benchmark subset.

```text
$SPACESET_DATA/sar2eo/
  SAR-EO/EO/{train,validation}/Gotcha….png
  SAR-EO/SAR/{train,validation}/Gotcha….png
  splits/{train.txt,test.txt,test_first4000.txt,monitor_train256.txt}
```

### SpaceNet6

The full run uses the official GeoSET 256 × 256 PNG chips and evaluates all four trained checkpoints. Prepare its Python dependencies, dataset and scorer before launching the run. The following commands create a virtual environment that shares the SPACE-SET installation. Keep it activated for this dataset's `check`, `train` and `eval` commands. [GeoSET SpaceNet6 protocol](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#spacenet6)

```bash
# Start in the activated spaceset Conda environment.
python -m venv --system-site-packages .venv-geoset
source .venv-geoset/bin/activate
python -m pip install -c requirements.txt -r requirements-paper-metrics.txt rasterio
python -c "import rasterio, pyiqa, lpips, pytorch_fid, torchmetrics"
```

Check out the exact GeoSET release used for the split, chip builder and scoring code. Set up the scorer's DINOv3 source alongside it.

```bash
GEODATA="$SPACESET_DATA/GeoSET"
export GEOSET_REPO="$GEODATA/source-59c965b0bbcdad00ec46cdf871fe998d6c4b30ec"
export GEOSET_DINO_REPO="$GEODATA/dinov3-6876159a"
export GEOSET_DINO_WEIGHTS="$GEODATA/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
mkdir -p "$GEODATA/spacenet6"
git clone https://github.com/KAIST-VICLab/GeoSET.git "$GEOSET_REPO"
git -C "$GEOSET_REPO" checkout 59c965b0bbcdad00ec46cdf871fe998d6c4b30ec
git clone https://github.com/facebookresearch/dinov3.git "$GEOSET_DINO_REPO"
git -C "$GEOSET_DINO_REPO" checkout 6876159a11b4df116f30f667f8c9888617df0751
```

Request Meta's original PyTorch checkpoint for **ViT-L/16 trained on SAT-493M** and save the downloaded `dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` at `$GEOSET_DINO_WEIGHTS`. The scorer checks that file's SHA-256. The training teachers in the next section use Hugging Face snapshots. [Meta weight access form](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads) · [DINOv3 pretrained weights](https://github.com/facebookresearch/dinov3#pretrained-models)

To build the chips, download the public Rotterdam training archive with the AWS CLI. Allow about 42 GB for the compressed archive plus space for extracted GeoTIFFs. If you already have chips produced from this GeoSET release, put `chips/{trainA,trainB,testA,testB}` under `$GEODATA/spacenet6/` and skip this block. [SpaceNet 6 imagery](https://spacenet.ai/sn6-challenge/) · [GeoSET chip builder](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/scripts/datasets/build_spacenet6.py)

```bash
archive=SN6_buildings_AOI_11_Rotterdam_train.tar.gz
aws s3 cp --no-sign-request \
  "s3://spacenet-dataset/spacenet/SN6_buildings/tarballs/$archive" "$GEODATA/$archive"
tar -xzf "$GEODATA/$archive" -C "$GEODATA/spacenet6" \
  ./train/AOI_11_Rotterdam/PS-RGB ./train/AOI_11_Rotterdam/SAR-Intensity
python "$GEOSET_REPO/scripts/datasets/build_spacenet6.py" --data-root "$GEODATA" --verify-stretch
```

The builder writes 2,558 training pairs and 495 test pairs under `$GEODATA/spacenet6/chips/`. The official train and test manifests stay under `$GEOSET_REPO/splits/spacenet6/`.

## 3. Download training weights

Request access to DINOv3 ViT-L/16 SAT for every dataset, and to the LVD teacher for SAR-EO or SpaceNet6. Log in using a Hugging Face account with access. QXS and SAR2Opt use the released ReFlowSET transformer for the respective dataset. SAR-EO and SpaceNet6 start the latent transformer from scratch and keep the pretrained VAE frozen. [DINOv3 SAT access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m) · [DINOv3 LVD access](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) · [ReFlowSET weights](https://huggingface.co/JeonghyeokDo/ReFlowSET)

```bash
hf auth login
# Set this to qxs, sar2opt, sar2eo or spacenet6 for your run.
DATASET=qxs
python scripts/prepare_weights.py --dataset "$DATASET"
```

Use `--dataset all` to prepare the shared weights for all four recipes. The default Hugging Face and Torch caches are `~/.cache/huggingface` and `~/.cache/torch`. To use custom caches, set `SPACESET_HF_HOME` and `SPACESET_TORCH_HOME` before setup. Set `HF_HOME` and `TORCH_HOME` to those same paths before running `hf auth login` so the upstream tools use the same credential and cache locations.

## 4. Check inputs, then train

With `DATASET` set to your chosen dataset, inspect the plan and run the input checks. These steps can run on CPU. A fresh run can report pending checkpoints that the earlier stages will produce. Start training only after resolving missing data, model or scorer input errors.

```bash
python train.py plan --dataset "$DATASET"
python train.py check --dataset "$DATASET"
python train.py train --dataset "$DATASET" --gpus 0,1
```

The last command starts the entire curriculum for one dataset. Use the two GPU indices assigned to your job. You can omit `--gpus` if your scheduler sets `CUDA_VISIBLE_DEVICES` to the two numeric indices. With the layout above you can start each full run directly.

```bash
# Pick one command per job.
python train.py train --dataset qxs --gpus 0,1
python train.py train --dataset sar2opt --gpus 0,1
python train.py train --dataset sar2eo --gpus 0,1
python train.py train --dataset spacenet6 --gpus 0,1
```

**QXS-SAROPT and SAR2Opt.** EO Pixel Transfer (`ept`) trains to 60,000 updates. SAR Pixel Adaptation (`spa`) continues to 120,000. Both Low-Step Flow Adaptation branches (`lfa1`, `lfa2`) start from that same SPA checkpoint and finish at 130,000. To train only the two-step branch and its prerequisites, use `python train.py train --dataset qxs --stage lfa2 --gpus 0,1`. Replace `qxs` with `sar2opt` for SAR2Opt.

**SAR-EO and SpaceNet6.** A 40,000-update ReFlowSET baseline (`latent`) precedes EPT 0–60k, SPA 60–120k and LFA 2-step 120–130k. On two GPUs the first three stages use 32 images per GPU with one accumulation step. LFA uses 16 per GPU with two accumulation steps. Both settings give 64 images per optimizer update. Here `--stage` selects one stage and later stages require their predecessor's completed checkpoint in the same run directory.

## Outputs, monitoring and restarts

By default the experiment is written under `$SPACESET_RUNS/<dataset>/`. Pass `--runs /path/to/another/runs` to use a different parent for a new experiment. `--data` overrides the input location for an individual command. Pass the *parent* of `QXSLAB_SAROPT/` or `SAR2OPT/` for the first two datasets. For SAR-EO pass the directory containing `SAR-EO/` and `splits/`. For SpaceNet6 pass the directory containing `chips/`.

| Dataset | Two-step checkpoint, relative to `$SPACESET_RUNS` |
|---|---|
| QXS-SAROPT | `qxs/lfa2/milestones/checkpoint-130000/` |
| SAR2Opt | `sar2opt/lfa2/milestones/checkpoint-130000/` |
| SAR-EO | `sar2eo/two_step/checkpoint-130000/` |
| SpaceNet6 | `spacenet6/space_set/full/milestones/checkpoint-130000/` |

Training progress appears in the launch terminal. To inspect a stage's TensorBoard events while it runs, open a second terminal with the training environment and the same `SPACESET_RUNS` setting. Run `tensorboard --logdir "$SPACESET_RUNS"` and open the local address it prints.

For QXS or SAR2Opt, repeating the training command verifies and reuses completed milestones. If training stopped inside a stage, preserve its unfinished directory by moving it aside, then repeat the command to restart that stage from its parent checkpoint. Keep the same data and output paths across stages.

For SAR-EO and SpaceNet6, resume an interrupted run from the latest native training state with the same inputs and run directory.

```bash
python train.py train --dataset sar2eo --run-dir "$SPACESET_RUNS/sar2eo" --resume --gpus 0,1
python train.py train --dataset spacenet6 --run-dir "$SPACESET_RUNS/spacenet6" --resume --gpus 0,1
```

SpaceNet6's full run evaluates ReFlowSET, EPT, SPA and LFA on all 495 test pairs. Find FID, DISTS, KID, DINO, LPIPS, SSIM and PSNR in `spacenet6/evaluation/{reflowset,ept,spa,lfa}/metrics.json` under the runs root. To score an already trained SpaceNet6 experiment, run the following from the SpaceNet6 environment.

```bash
python engine/datasets/spacenet6/run.py eval --stage all \
  --data "$SPACESET_DATA/GeoSET/spacenet6" --run-dir "$SPACESET_RUNS/spacenet6" --gpus 0,1
```

## Attribution

The repository includes the project license and notices for the training components. Consult the dataset and upstream weight providers' terms when obtaining those inputs. [Project license](LICENSE) · [ReFlowSET code license](engine/ReFlowSET/LICENSE) · [ReFlowSET weight terms](engine/ReFlowSET/LICENSE-WEIGHTS.md) · [ReFlowSET notices](engine/ReFlowSET/NOTICE) · [PixelDiT notice](engine/common/third_party/PixelDiT_NOTICE.md) · [PixelDiT license](engine/common/third_party/PixelDiT_LICENSE)

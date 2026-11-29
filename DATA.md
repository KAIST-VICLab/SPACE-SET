# Data

SPACE-SET is trained on paired synthetic aperture radar (SAR) and electro-optical (EO) images. The main experiments use
QXS-SAROPT and SAR2Opt; the repository also includes training for SAR-EO and SpaceNet6. No imagery is redistributed
here: obtain each dataset from its distributor and arrange it as below. Use of each dataset is subject to its
distributor's terms.

| Dataset | `--dataset` | Train / test pairs | Source | Split lists |
|---|---|---:|---|---|
| QXS-SAROPT | `qxs` | 16,001 / 3,999 | [QXS-SAROPT](https://github.com/yaoxu008/QXS-SAROPT), on request from the authors | bundled in [`engine/ReFlowSET/splits/`](engine/ReFlowSET/splits/) |
| SAR2Opt | `sar2opt` | 1,450 / 627 | [SAR2Opt](https://github.com/MarsZhaoYT/SAR2Opt-Heterogeneous-Dataset), Google Drive or Baidu | bundled in [`engine/ReFlowSET/splits/`](engine/ReFlowSET/splits/) |
| SAR-EO | `sar2eo` | 68,151 / 21,260 | [E3Diff release](https://github.com/DeepSARRS/E3Diff), seven RAR volumes | [GeoSET protocol](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#sar2eo), written by the preparation script |
| SpaceNet6 (GeoSET 256 px) | `spacenet6` | 2,558 / 495 | [SpaceNet 6](https://spacenet.ai/sn6-challenge/), public AWS archive | [GeoSET protocol](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#spacenet6), in the GeoSET repository |

## Directory layout

Run the commands in this file from the repository root with the `spaceset` environment active. The examples keep every
dataset under `$SPACESET_DATA`; change the path if your data lives on another disk.

```bash
export SPACESET_DATA="$PWD/data"
mkdir -p "$SPACESET_DATA"
```

```text
$SPACESET_DATA/
├── QXSLAB_SAROPT/
│   ├── opt_256_oc_0.2/1.png        EO
│   └── sar_256_oc_0.2/1.png        SAR, same file name
├── SAR2OPT/
│   ├── trainA/, testA/             SAR JPEGs
│   └── trainB/, testB/             matching EO JPEGs
├── sar2eo/
│   ├── SAR-EO/{EO,SAR}/{train,validation}/Gotcha*.png
│   └── splits/{train.txt,test.txt,test_first4000.txt,monitor_train256.txt}
└── GeoSET/
    ├── spacenet6/chips/{trainA,trainB,testA,testB}/
    ├── source-59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/     GeoSET repository at the pinned commit
    ├── dinov3-6876159a/                                     DINOv3 repository at the pinned commit
    └── dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth          DINOv3 SAT-493M checkpoint used by the scorer
```

`--data` overrides the input location for a single command: pass the parent of `QXSLAB_SAROPT/` or `SAR2OPT/` for the
two main datasets, the directory that contains `SAR-EO/` and `splits/` for SAR-EO, and the directory that contains
`chips/` for SpaceNet6.

## Datasets

### QXS-SAROPT

- **Download:** request the dataset from the authors at <https://github.com/yaoxu008/QXS-SAROPT>.
- **Content:** 20,000 pairs of 256 × 256 PNG images.
- **Preparation:** extract its two image folders, `opt_256_oc_0.2/` and `sar_256_oc_0.2/`, under `QXSLAB_SAROPT/`.
  Keep the original file names and image dimensions.
- **Split:** 16,001 training and 3,999 test pairs, listed in
  [`engine/ReFlowSET/splits/qxs-saropt/`](engine/ReFlowSET/splits/qxs-saropt/).

### SAR2Opt

- **Download:** the dataset archive from the authors' Google Drive or Baidu link at
  <https://github.com/MarsZhaoYT/SAR2Opt-Heterogeneous-Dataset>.
- **Content:** 2,077 pairs of 600 × 600 JPEG images. Training uses random 512 × 512 crops and evaluation the center
  512 × 512 crop.
- **Preparation:** place its four folders, `trainA/`, `trainB/`, `testA/` and `testB/`, under `SAR2OPT/`. Keep the
  original file names and image dimensions.
- **Split:** 1,450 training and 627 test pairs, listed in
  [`engine/ReFlowSET/splits/sar2opt/`](engine/ReFlowSET/splits/sar2opt/).

### SAR-EO

- **Download:** the seven E3Diff volumes, `SAR-EO.part1.rar` through `SAR-EO.part7.rar`, from
  <https://github.com/DeepSARRS/E3Diff> into the same folder.
  `python engine/datasets/sareo/prepare_sar2eo.py --source` prints the download details.
- **Content:** 89,411 pairs of 256 × 256 single-channel PNG images.
- **Preparation:** install `unrar` or a 7-Zip build that can extract RAR5, and run the helper with the path of the
  first volume on your machine:

```bash
python engine/datasets/sareo/prepare_sar2eo.py \
  --data-root "$SPACESET_DATA/sar2eo" --fetch-splits \
  --archive /path/to/downloads/SAR-EO.part1.rar
```

If the images are already extracted, put `SAR-EO/` inside `$SPACESET_DATA/sar2eo/` and run the same command without
`--archive` and its argument. The helper verifies the image contents and writes the split files under `splits/`.

- **Split:** the [GeoSET protocol](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#sar2eo).
  The folder named `validation` supplies the 21,260 test pairs; GeoSET also defines a 4,000-pair benchmark subset.

### SpaceNet6

SpaceNet6 training uses the official [GeoSET](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/docs/DATASETS.md#spacenet6)
256 × 256 PNG chips and evaluates all four trained checkpoints, so the scorer and its Python dependencies are prepared
together with the dataset, before the run is launched.

**1. Environment.** Create a virtual environment that shares the SPACE-SET installation and adds the scoring packages
and `rasterio`, which the GeoSET chip builder needs. Keep it activated for this dataset's `check`, `train` and `eval`
commands:

```bash
# Start in the activated spaceset Conda environment.
python -m venv --system-site-packages .venv-geoset
source .venv-geoset/bin/activate
python -m pip install -c requirements.txt -r requirements-paper-metrics.txt rasterio
python -c "import rasterio, pyiqa, lpips, pytorch_fid, torchmetrics"
```

**2. GeoSET and DINOv3 sources.** Check out the exact GeoSET release used for the split, the chip builder and the
scoring code, and the DINOv3 source used by the scorer alongside it:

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

**3. DINOv3 scorer weights.** Request Meta's original PyTorch checkpoint for **ViT-L/16 trained on SAT-493M**
([access form](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads),
[pretrained models](https://github.com/facebookresearch/dinov3#pretrained-models)) and save the downloaded
`dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth` at `$GEOSET_DINO_WEIGHTS`. The scorer checks the SHA-256 of that file.
The training teachers use the Hugging Face snapshots fetched by `scripts/prepare_weights.py` instead.

**4. Chips.** Download the public Rotterdam training archive with the AWS CLI and build the chips with the
[GeoSET chip builder](https://github.com/KAIST-VICLab/GeoSET/blob/59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/scripts/datasets/build_spacenet6.py).
Allow about 42 GB for the compressed archive plus space for the extracted GeoTIFFs. If you already have chips produced
from this GeoSET release, put `chips/{trainA,trainB,testA,testB}` under `$GEODATA/spacenet6/` and skip this step.

```bash
archive=SN6_buildings_AOI_11_Rotterdam_train.tar.gz
aws s3 cp --no-sign-request \
  "s3://spacenet-dataset/spacenet/SN6_buildings/tarballs/$archive" "$GEODATA/$archive"
tar -xzf "$GEODATA/$archive" -C "$GEODATA/spacenet6" \
  ./train/AOI_11_Rotterdam/PS-RGB ./train/AOI_11_Rotterdam/SAR-Intensity
python "$GEOSET_REPO/scripts/datasets/build_spacenet6.py" --data-root "$GEODATA" --verify-stretch
```

The builder writes 2,558 training pairs and 495 test pairs under `$GEODATA/spacenet6/chips/`. The official train and
test manifests stay under `$GEOSET_REPO/splits/spacenet6/`.

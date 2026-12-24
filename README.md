# DualKAN-Mamba for Infrared Small Target Detection

[**Trained models**](#results-and-trained-models) · [**Datasets**](#1-data) · [**Train**](#3-train) · [**Test and demo**](#4-test-and-demo)

## Structure

![DualKAN-Mamba network with target and background branches and a ratio head](Fig/architecture.svg)

## Introduction

DualKAN-Mamba detects small targets in a single infrared image. A shared encoder extracts features for two branches that estimate the target and the background separately.

1. **Target estimation.** A wavelet KAN processes the encoded features. A U-shaped decoder fuses features from multiple scales to recover the target map **T**.
2. **Background estimation.** A Gaussian KAN and four directional Mamba-3 scans model the surrounding scene. Spatially adaptive Gaussian smoothing produces the background map **B**.
3. **Detection.** The ratio of target response to background response determines the probability of a target at each pixel. The released models use a threshold of 0.3.

See the [detector](model/dual_kan.py), [background branch](model/mamba_bg.py) and [scan implementation](model/layers/mamba_scan.py).

## Usage

### 1. Data

Download each dataset from its authors. Use the **included split IDs** to match the reported experiments. Each dataset has its own model.

| Dataset | Source | Split files | Train | Test |
| --- | --- | --- | ---: | ---: |
| SIRST v1 (NUAA-SIRST) | [Download](https://github.com/YimianDai/sirst) | [img_idx](datasets/NUAA-SIRST/img_idx/) | 213 | 214 |
| NUDT-SIRST | [Download](https://github.com/YeRen123455/Infrared-Small-Target-Detection) | [img_idx](datasets/NUDT-SIRST/img_idx/) | 663 | 664 |
| IRSTD-1K | [Download](https://github.com/RuiZhang97/ISNet) | [img_idx](datasets/IRSTD-1K/img_idx/) | 800 | 201 |

Place the extracted images and masks alongside the supplied ID lists. Keep the nested folders and mask suffix for SIRST v1.

```text
datasets/
├── NUAA-SIRST/
│   ├── images/images/<id>.png
│   ├── masks/masks/<id>_pixels0.png
│   └── img_idx/{train,test}_NUAA-SIRST.txt
├── NUDT-SIRST/
│   ├── images/<id>.png
│   ├── masks/<id>.png
│   └── img_idx/{train,test}_NUDT-SIRST.txt
└── IRSTD-1K/
    ├── images/<id>.png
    ├── masks/<id>.png
    └── img_idx/{train,test}_IRSTD-1K.txt
```

If your images are stored elsewhere, pass `--data-root /path/to/dataset` to either script. The ID lists still come from this repository.

### 2. Environment

For training and GPU evaluation, use Linux with a CUDA GPU. Install compatible PyTorch and torchvision builds first. The [original environment](environment.txt) lists the versions used for training.

```bash
python -m pip install -r requirements.txt
python -m pip install mamba-ssm==2.3.2.post1 --no-build-isolation
python -c "from mamba_ssm.modules.mamba3 import Mamba3"
```

CPU checks and demos use the included reference implementation and can skip the last two commands.

### 3. Train

Run one command from the repository root for your dataset. Add `--check-only` to verify all image paths, masks and split hashes before training.

```bash
python train.py --dataset NUAA-SIRST
python train.py --dataset NUDT-SIRST
python train.py --dataset IRSTD-1K
```

For NUDT-SIRST, this command trains the base detector. The released weights also include the trained boundary and dense fusion heads.

Each run creates a fresh directory under `outputs/<dataset>/`. Use `--output` to select a new location for another run. See [training schedules](util/README.md) for details.

### 4. Test and demo

The trained weights are included in [weights/](weights/). The evaluator automatically selects the inference protocol for each checkpoint.

```bash
python test.py --dataset NUAA-SIRST
python test.py --dataset NUDT-SIRST
python test.py --dataset IRSTD-1K
```

To verify a checkpoint without images, run the first command below. To save a binary prediction for the first test image on CPU, run the second after installing the dataset.

```bash
python test.py --dataset NUAA-SIRST --check-only
python test.py --dataset NUAA-SIRST --device cpu --limit 1 --save-dir outputs/demo
```

Use a new directory for `--save-dir`. Omit `--limit` for full evaluation. Pass `--checkpoint path/to/model.pth` to evaluate your own weights. The CPU backend is slower and can differ numerically from the CUDA kernel.

## Results and trained models

Each download contains a PyTorch state dict with model parameters and buffers only. [SHA-256 checksums](weights/SHA256SUMS) are provided for verification.

| Dataset | IoU (%) | nIoU (%) | Pd (%) | Fa (×10⁻⁶) | F1 (%) | Model |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [NUAA-SIRST](configs/NUAA-SIRST.yaml) | 77.60 | 75.30 | 95.83 | 23.51 | 95.47 | [Download](https://github.com/rzh0218/DualKAN-Mamba/raw/refs/heads/main/weights/NUAA-SIRST.pth) |
| [NUDT-SIRST](configs/NUDT-SIRST.yaml) | 95.20 | 94.76 | 98.62 | 1.84 | 98.94 | [Download](https://github.com/rzh0218/DualKAN-Mamba/raw/refs/heads/main/weights/NUDT-SIRST.pth) |
| [IRSTD-1K](configs/IRSTD-1K.yaml) | 70.45 | 66.23 | 89.90 | 25.66 | 88.12 | [Download](https://github.com/rzh0218/DualKAN-Mamba/raw/refs/heads/main/weights/IRSTD-1K.pth) |

**Inference.** NUAA-SIRST and IRSTD-1K use one view. NUDT-SIRST uses [eight-view fusion](model/nudt_fusion.py) with the base detector, boundary refiner and dense fusion heads included in a single download. A pixel must exceed 0.3 in the mean prediction and in at least five views. After alignment to the native grid, components smaller than three pixels are removed.

**Metrics.** The table reports the paper results for 512 × 512 grayscale inputs. Pd and object F1 use one-to-one component matching with IoU above 0.3. The evaluator prints IoU, nIoU, Pd and F1 as fractions and Fa as false-alarm pixels per million using the [SP-KAN centroid convention](evaluation/spkan_fa.py).

## Acknowledgments

We thank the authors of [SP-KAN](https://github.com/xdFai/SP-KAN) for the repository layout and false-alarm evaluation convention, [Mamba](https://github.com/state-spaces/mamba) for the sequence model, and the dataset authors for their public benchmarks.

## Citation

To reference this implementation, cite the software and include the commit you used.

```bibtex
@misc{dualkan_mamba,
  author = {{rzh0218}},
  title = {{DualKAN-Mamba} for Infrared Small Target Detection},
  howpublished = {GitHub repository},
  url = {https://github.com/rzh0218/DualKAN-Mamba}
}
```

## Contact

Please open a [GitHub issue](https://github.com/rzh0218/DualKAN-Mamba/issues) with the dataset, command and environment details.

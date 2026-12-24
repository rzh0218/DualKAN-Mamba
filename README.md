# DualKAN-Mamba

Single-frame infrared small target detection with a shared encoder, a wavelet KAN target branch and a Gaussian KAN background branch with Mamba-3. Each dataset directory keeps its own model, training code, configuration and split IDs. The original experiments used different KAN depths and training schedules.

## Single-view results

| Dataset | Train / test | KAN depth per branch | Selected epoch | IoU (%) | nIoU (%) | Pd (%) | Object F1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [NUAA-SIRST](NUAA-SIRST/) | 213 / 214 | 4 | 168 | 77.60 | 75.30 | 95.83 | 95.47 |
| [NUDT-SIRST](NUDT-SIRST/) | 663 / 664 | 3 | 575 | 94.53 | 93.95 | 98.73 | 96.78 |
| [IRSTD-1K](IRSTD-1K/) | 800 / 201 | 3 | 267 | 70.45 | 66.23 | 89.90 | 88.12 |

These are historical runs. **The test set was used for checkpoint selection** in all three experiments. There was no separate validation set. The numbers are development results and may be optimistic. The release has been checked against the split hashes and checkpoint structures. Full GPU training and evaluation have not been repeated for this release.

Inputs are 512 × 512 grayscale images. Each prediction uses one forward pass, a probability threshold of 0.3 and a minimum area of one pixel. Pd and F1 use one-to-one matching of connected components with IoU above 0.3. The evaluator reports false-alarm pixels per million using the SP-KAN centroid rule, including its handling of equal-area components.

## Setup

Use Linux and a CUDA GPU for training. Install a matching PyTorch and torchvision build, then install the Python dependencies and a Mamba distribution providing the Mamba-3 SISO kernel. [environment.txt](environment.txt) records the original server package versions for reference.

```bash
python -m pip install -r requirements.txt
python -m pip install mamba-ssm --no-build-isolation
python -c "from mamba_ssm.modules.mamba3 import Mamba3"
```

Obtain the datasets separately and place them under the repository root. The split files contain image IDs without extensions.

| Dataset folder | Image | Mask |
| --- | --- | --- |
| `datasets/NUAA-SIRST/` | `images/images/<id>.png` | `masks/masks/<id>_pixels0.png` |
| `datasets/NUDT-SIRST/` | `images/<id>.png` | `masks/<id>.png` |
| `datasets/IRSTD-1K/` | `images/<id>.png` | `masks/<id>.png` |

## Training

Run these commands from the repository root. Use a clean output directory for each run.

### NUAA-SIRST

The full model is A0. The same entry point supports the A1–A9 ablations. Training runs for 200 joint epochs with batch size 4.

```bash
python NUAA-SIRST/experiments/nuaa_ablation_depth4_tau005/run.py check --group A0
python NUAA-SIRST/experiments/nuaa_ablation_depth4_tau005/run.py train --group A0
```

### NUDT-SIRST

Use batch size 8 with 20 warmup epochs and 280 cosine epochs. The continuation scripts restore optimizer and scaler state, keep the endpoint learning rates and reset the seed at the recorded restart boundaries. Run them in the order below, keeping the default output paths. The original checkpoints did not store RNG state, so identical stochastic trajectories are not guaranteed.

```bash
python NUDT-SIRST/suite.py --mode preflight
python NUDT-SIRST/suite.py --mode run
python NUDT-SIRST/continue328.py
python NUDT-SIRST/continue350.py
python NUDT-SIRST/continue500.py
python NUDT-SIRST/continue600.py
```

### IRSTD-1K

This run uses 600 joint epochs, including 20 warmup epochs, with batch size 8.

```bash
python IRSTD-1K/check.py
python IRSTD-1K/irstd_train.py
```

## Evaluation

Use a locally trained checkpoint for the corresponding dataset. No datasets, checkpoints or training logs are distributed here. Replace the path below with your own file. The first command verifies the split IDs and loads the state dict strictly using the CPU reference implementation. The second evaluates the test split on CUDA and prints IoU, nIoU, Pd and F1 as fractions.

```bash
python evaluate.py NUAA-SIRST /path/to/model.pth --check-only
python evaluate.py NUAA-SIRST /path/to/model.pth
```

Other dataset arguments are `NUDT-SIRST` and `IRSTD-1K`. Pass `--data-root` to override the dataset folder during evaluation. The optional `--device cpu` reference backend can be slow and can differ numerically from the CUDA kernel.

## Additional experiments

[ablations](ablations/) holds only the files that differ from the NUAA baseline. Materialize a variant in a new directory before running it. The example checks K1. Use `direct_sigmoid` with R5 for the direct readout or `progressive` with `experiments/nuaa_progressive_20261215/run.py` for progressive builds. The progressive script runs its groups locally without relying on archived logs.

```bash
python ablations/prepare.py kan_controls outputs/controls
python outputs/controls/experiments/nuaa_ablation_depth4_tau005/run.py check --suite controls --group K1 --data-root datasets/NUAA-SIRST
```

[evaluation/benchmark.py](evaluation/benchmark.py) targets the original NUAA A0 checkpoint at epoch 168 and checks its metadata. The [false-alarm implementation](evaluation/spkan_fa.py) follows the evaluation convention of SP-KAN. Training uses Mamba-3 from the Mamba project and includes a scale-and-location sensitive loss term.

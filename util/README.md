# Training schedules and ablations

[train.py](../train.py) assembles a self-contained source snapshot in a new run directory. [test.py](../test.py) does the same in a temporary directory. The [assembler](project.py) combines [model](../model/) and [shared utilities](shared/), applies the three-layer overrides for NUDT-SIRST and IRSTD-1K, then adds the [dataset recipe](recipes/). This preserves the original imports and split names without storing three copies of the shared code.

| Dataset | KAN depth per branch | Batch | Training schedule |
| --- | ---: | ---: | --- |
| NUAA-SIRST | 4 | 4 | 200 joint epochs |
| NUDT-SIRST | 3 | 8 | 20 warmup and 280 cosine epochs, then continuation to epochs 328, 350, 500 and 600 |
| IRSTD-1K | 3 | 8 | 20 warmup and 580 cosine epochs |

NUDT-SIRST continuation restores the optimizer and scaler, keeps the endpoint learning rates and resets the seed. The original checkpoints omitted RNG state, so retraining may produce different results. The released state dicts support inference and omit optimizer state.

Add `--prepare-only` to inspect the snapshot and commands without starting training. NUAA-SIRST uses the [A0 recipe](recipes/NUAA-SIRST/experiments/nuaa_ablation_depth4_tau005/run.py) for the full model and supports `--group A1` through `--group A9`. Use a fresh output directory for each run.

```bash
python train.py --dataset NUAA-SIRST --group A4 --output outputs/nuaa-A4
```

The [additional experiments](../ablations/) contain changes relative to the NUAA baseline. Prepare a separate directory before running an experiment.

```bash
python ablations/prepare.py kan_controls outputs/controls
python outputs/controls/experiments/nuaa_ablation_depth4_tau005/run.py check --suite controls --group K1 --data-root datasets/NUAA-SIRST
```

Other variants include `direct_sigmoid` with R5 and `progressive` with `experiments/nuaa_progressive_20261215/run.py`. The archival [benchmark](../evaluation/benchmark.py) requires the original NUAA A0 checkpoint including training metadata.

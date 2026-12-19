# Phase-5 CPU feasibility record

**Status:** training-only systems evidence, not model-quality evidence. The user approved batch 128, two CPU threads, channels-last, and the documented DenseNet-121 CIFAR adapter for protocol freeze/push only. The full 18-lineage bank has not been trained and no Phase-5 checkpoint or reserved-image behavior has been measured.

## Feasibility estimate recorded from prior training-only runs

Six isolated five-step pilots used the actual 48,000-image training complement, batch 128, channels-last, and two threads; the first step was treated as warm-up. The resulting optimizer-step projection is **234,496 seconds (65.14 hours)** for 375 steps/epoch × 20 epochs × three recipes per family. It excludes epoch-level input loading, normalization, checkpoint writing, and evaluation and is not a wall-time guarantee.

| Family | Mean step (s) | Peak process RSS (MiB) | Projected family optimizer-step time (h) |
|---|---:|---:|---:|
| ResNet-18 | 2.534 | 1,785.0 | 15.84 |
| WideResNet-28-4 | 3.658 | 2,127.9 | 22.86 |
| DenseNet-121, stride-2/checkpointed | 1.903 | 1,816.5 | 11.90 |
| MobileNetV3-Large | 0.545 | 1,477.4 | 3.40 |
| EfficientNet-B0 | 0.984 | 1,869.2 | 6.15 |
| ConvNeXt-Tiny | 0.798 | 1,568.0 | 4.99 |
| **18-lineage total** |  | **2,127.9 max** | **65.14** |

The full-precision aggregate projection and reconstruction provenance are recorded in `results/TRAIN_ONLY_CPU_PILOTS.json`. The prior continuation branch's per-family raw pilot JSONs were not present on this clean branch, so this compact record carries forward the preceding session's logged output (per-family means rounded to six decimals); it is not a new pilot executed during this freeze-only continuation.

## Earlier systems screen

A prior synthetic-input CPU screen compared NCHW and channels-last at batch 128/256. The batch-128 NCHW projection was 90.27 hours versus 60.72 hours for channels-last (32.7% lower) using the same optimizer-update count. By family, the synthetic batch-128 NCHW → channels-last step seconds were: ResNet-18 3.478 → 2.356; WideResNet-28-4 5.218 → 3.391; DenseNet-121 2.691 → 1.922; MobileNetV3-Large 0.921 → 0.484; EfficientNet-B0 1.403 → 0.842; ConvNeXt-Tiny 0.732 → 0.721. The synthetic screen is not the final runtime estimate.

Single-thread channels-last projected 107.67 hours; batch-256 channels-last projected 62.55 hours at higher memory use, while batch-256 NCHW projected 93.93 hours. The approved batch size remains 128. `torch.compile` was not usable in the prior environment because `Python.h` was absent; no compile speedup is assumed.

## Limits

- Short pilots are not full epochs and do not validate convergence, accuracy, or forecast quality.
- The projection omits substantial data-loader, checkpoint, and evaluation overhead.
- The reserved images were not used for any model behavior evaluation in these pilots.
- CPU feasibility evidence does not authorize full-bank training or confirmation evaluation.

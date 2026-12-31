<div align="left">
<img src="./logo/logo-main-arctic.png" width = "25%" />
</div>

# `GNEP`

Copyright (2025) Hongfu Huang.
This is the GPUMD potential extension package GNEP (Gradient-optimized Neuroevolution Potential).
This software is distributed under the GNU General Public License (GPL) version 3.

## Single-GPU training benchmark

The [six-dataset benchmark](./local/benchmark-20261230/) compares GNEP and
full-batch NEP on one NVIDIA A100. It reports train RMSE at equal wall time
and the time each method took to reach the same error targets.

[English figures (PDF)](./local/benchmark-20261230/GNEP-NEP-train-RMSE.pdf) · [中文图集 (PDF)](./local/benchmark-20261230/GNEP-NEP-train-RMSE-zh.pdf) · [Data](./local/benchmark-20261230/data/)

## Prerequisites

* You need to have a GPU card with compute capability no less than 3.5, a `CUDA` toolkit no older than `CUDA` 9.0 and A compiler that supports `C++14`.
* Works for both Linux (with GCC) and Windows (with MSVC) operating systems. 

## Compile
* Go to the `src` directory and type `make gnep`.
* The `gnep` executable will be generated in the `src` directory. The `gpumd`
  and `nep` targets can be built separately when needed.

## Run
Go to the directory containing `gnep.in` and the training data, then select the
GPU devices with `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0 path/to/gnep
CUDA_VISIBLE_DEVICES=0,1 path/to/gnep
CUDA_VISIBLE_DEVICES=0,1,2,3 path/to/gnep
```

GNEP uses all useful visible GPUs on one node. Device 0 means the first logical
device after applying `CUDA_VISIBLE_DEVICES`; it does not need to be physical
GPU 0.

## How to use?
### input file `gnep.in`
```bash
prediction          0
#restart            0     # training only: 0 fresh, 1 resume, 2 fine-tune
output_descriptor   2
type                2 Ge Se
cutoff              7 5
n_max               10 8
l_max               4     # only 3-body：max 8
basis_size          8 8
neuron              70
#energy_shift       1
#lambda_e           1.0          
#lambda_f           2.0        
#lambda_v           0.1
#weight_decay       0.0001  # Applicable to AdamW
#start_lr           0.001
#stop_lr            0.0000001
#lr_schedule        shoulder          # default: cosine
#lr_cos_restart     1 1 10 2.0 0.8   # minimal: lr_cos_restart 1
batch               4     # global batch size across all visible GPUs
epoch               400
seed                20260831  # optional reproducible initialization and shuffle

```

## Resuming training and fine-tuning

Use `restart` in `gnep.in` to choose how training starts. Omit it for
`prediction 1`. To keep previous results, use a new working directory.
GNEP appends to `loss.out` and replaces the model and checkpoint at each report.

| Setting | When to use it | What GNEP loads |
|---|---|---|
| `restart 0` | Train from scratch | Ignores both `gnep.restart` and `nep.txt`. |
| `restart 1` | Resume an interrupted run | Restores the full training state from a version 2 `gnep.restart`. |
| `restart 2` | Fine-tune a saved potential | Loads weights and descriptor scales from a version 2 `gnep.restart`, or from a compatible `format_version 1` `nep.txt` if the checkpoint is absent. |

**Omitting `restart` never resumes the original schedule.** Without
`gnep.restart`, training starts from scratch even if `nep.txt` exists. With a
version 2 checkpoint, GNEP starts a new fine-tuning run even if the previous
run was interrupted. If an existing checkpoint fails validation, GNEP stops
even when `nep.txt` is available.

### Resume the original run

If a 200-epoch run stopped after saving epoch 100, keep the original
`gnep.in`, data files and `gnep.restart` together. Set these lines in
`gnep.in` and run `gnep` again.

```text
restart 1
epoch 200
```

Training continues at epoch 101. Keep the original **total** epoch count,
model settings, training and test data (including order and labels), global
batch size, loss weights, optimizer and learning-rate schedule. GNEP restores
the weights, descriptor scales, Adam moments, clipping average, step count,
batch order and shuffle generator. The saved shuffle state takes precedence
over `seed`. You can change the GPU count, though floating-point reductions
can affect bitwise reproducibility.

GNEP atomically replaces `gnep.restart` at each report, every epoch by
default. A version 2 file contains `# gnep_restart_version 2`. The first
number on the `# progress` line is the last saved epoch. If training stopped
during output, `loss.out` may contain later rows. Keep only rows through
the saved epoch when joining the logs.

### Fine-tune a saved potential

If the original plan was `epoch 100` and it finished, `restart 1` cannot
extend it to 200 epochs. To train for 100 more epochs, copy the checkpoint
or the matching `nep.txt` into a new working directory with the data and
`gnep.in`. Update the following settings and run `gnep`.

```text
restart 2
epoch 100
start_lr 0.0001
stop_lr 1e-7
```

Adam, gradient clipping, batch shuffling and the learning-rate schedule
start over. With the default schedule, the rate warms up from `stop_lr` to
the new `start_lr`. You can change the data, global batch size and loss
weights. Keep the element order, descriptors, network and ZBL settings
unchanged. The separate `lr_cos_restart` keyword controls learning-rate
cycles within a run.

**Legacy checkpoints** contain weights only. Omitting `restart` preserves
the old behavior of recomputing descriptor scales, which can change the
potential. Both explicit loading modes reject these files. To fine-tune
an older model, use `restart 2` with its compatible `nep.txt` and leave
`gnep.restart` out of the new directory.

## Learning rate schedule

GNEP uses one epoch of linear warmup followed by cosine decay by default.
To keep the learning rate higher for longer without restarting it, add
the following line to `gnep.in`:

```text
lr_schedule shoulder
```

Use `lr_schedule cosine` or omit the line for the default schedule.
Specify `lr_schedule` at most once. For cosine annealing with warm restarts,
use `lr_cos_restart 1` instead. GNEP rejects inputs containing both keywords,
even if `lr_cos_restart` is set to `0`.

Both schedules warm up from `stop_lr` toward `start_lr`. The first update
after warmup uses `start_lr`. For a one-epoch run, only warmup applies.
Let `t` count updates from zero after warmup and `T` be the total number
of updates after warmup. At each update, GNEP computes

```text
c  = (1 + cos(pi * t / T)) / 2
lr = stop_lr + (start_lr - stop_lr) * f
```

| Schedule | Decay factor `f` | Factor halfway through decay |
|---|---|---:|
| `cosine` (default) | `c` | 0.50 |
| `shoulder` | `c * (2 - c)` | 0.75 |

For example, with `start_lr 0.002` and `stop_lr 0.0000001`, the learning
rate halfway through decay is approximately 0.001 for `cosine` and 0.0015
for `shoulder`. Both schedules use the same peak rate and number of updates.

## Energy reference initialization

For fresh training, `energy_shift 1` fits one reference energy per element
to the training configurations. The default, `energy_shift 0`, keeps random
initialization. The fit uses a separate row for every configuration, regardless
of batch size or GPU assignment. It minimizes the sum of the squares of

```text
weight * (sum_t(count_t * reference_t) - total_energy) / number_of_atoms
```

The double-precision SVD gives the minimum-norm solution for dependent
compositions and a zero shift for missing elements. The network subtracts
the output bias, so each bias starts at the negative of the fitted reference
plus its usual random perturbation. The training labels are unchanged.
Loading a saved model or checkpoint skips the fit.

### Effect on training loss

The GST example below compares `energy_shift 0` and `energy_shift 1` with
the same executable and data split (2,633 training and 673 test structures).
Each pair used the same A100 and seed. The lines show the median of column 2
of `loss.out` over seeds 1234567, 20261219 and 42. Shading spans the three
runs. Both axes use logarithmic scales.

![GST training loss with and without energy reference initialization](./local/gnep-energy-shift-loss.png)

| Batch | Epoch 1, off | Epoch 1, on | Epoch 200, off | Epoch 200, on |
|---:|---:|---:|---:|---:|
| 1 | 2.73762 | 1.09420 | 0.36340 | 0.36481 |
| 2 | 3.08555 | 1.15744 | 0.35987 | 0.36219 |
| 4 | 3.48199 | 1.20472 | 0.36399 | 0.36770 |
| 2633 | 5.49697 | 1.78094 | 1.39978 | 0.85144 |

With these settings the fit lowered the first-epoch loss at every batch size.
By epoch 200 the full-batch loss was 39% lower, while the mini-batch medians
were 0.4–1.0% higher. Each epoch uses one update for the full batch and up
to 2,633 updates for mini-batches. The training loss accumulates errors before
each update. Evaluate the saved model on held-out structures to assess accuracy.

The comparison used `type 3 Ge Sb Te`, `cutoff 6 4`, `n_max 4 4`,
`basis_size 8 8`, `l_max 4`, `neuron 30`, `start_lr 0.002`, and
energy, force and virial loss weights of 1, 2 and 0.1, respectively.

## Global batch size and multi-GPU efficiency

`batch` is the number of complete configurations used by one global Adam
update across all visible GPUs. It is **not** a per-GPU batch size. A
configuration is assigned to exactly one GPU and its atoms and neighbor graph
are never split between devices.

The number of GPUs doing useful work in one step is:

```text
active GPUs = min(visible GPUs, configurations in the current global batch)
```

Therefore:

* `batch 1` is valid and trains correctly, but only one GPU is active per step.
* For two GPUs, use a global batch of at least 2 to make both GPUs useful.
* For four GPUs, use a global batch of at least 4 to make all four GPUs useful.
* A final incomplete batch can activate fewer GPUs.
* `batch 4` on four GPUs performs one synchronized update from four
  configurations. It is not the same as four independent `batch 1` updates.

Keep the **same global batch** when comparing one-, two-, and four-GPU speed or
numerical results. For example, use `batch 80` in all three runs rather than
scaling it to 80, 160, and 320. Changing the global batch changes the number of
configurations contributing to each Adam update and can change the training
trajectory.

Very small configurations or a small global batch may be slower on multiple
GPUs because host threads, gradient reduction, and synchronization cost more
than the useful GPU calculation. Choose a batch large enough to provide useful
work per device, while respecting GPU memory and the desired optimization
behavior. Exclude the first warm-up step when benchmarking.

The following validation result is an example, not a performance guarantee. It
used 3810 training configurations, 100 test configurations, the same global
`batch 80`, and RTX 4090 GPUs:

| Visible GPUs | Median step time | Speedup vs. 1 GPU | Peak memory per GPU |
|---:|---:|---:|---:|
| 1 | 0.462856 s | 1.00x | 21582 MiB |
| 2 | 0.263450 s | 1.76x | 11388 / 11246 MiB |
| 4 | 0.151553 s | 3.05x | 6290 / 6068 / 6068 / 6074 MiB |

The estimated parallel efficiency is `eta = speedup / visible GPUs`: 87.8% for
two GPUs and 76.4% for four GPUs in this workload. The left panel below shows
that changing only the number of visible GPUs does not change the serialized
Loss trajectory; the right panel compares measured and ideal linear speedup.

![GNEP parallel Loss and multi-GPU efficiency](./local/gnep-parallel-efficiency.png)

The one-, two-, and four-GPU runs produced identical serialized loss and RMSE
trajectories. Their final model and restart values differed by at most
`6e-8`, which is floating-point reduction noise.

## GPUMD & NEP Manual
Some similar parameter settings and explanations can be found in the GPUMD manual:
* Latest released version: https://gpumd.org/

## References

[Huang2026] Hongfu Huang, Junhao Peng, Kaiqi Li, Jian Zhou, Zhimei Sun, [Efficient GPU-accelerated training of a neuroevolution potential with analytical gradients](https://doi.org/10.1016/j.cpc.2025.109994),
Computer Physics Communications **320**, 109994 (2026).

# GNEP and NEP training on one A100

[English PDF](GNEP-NEP-train-RMSE.pdf) · [中文图集](GNEP-NEP-train-RMSE-zh.pdf) · [English figures](figures) · [中文单图](figures-zh) · [Data](data)

## Train RMSE at equal training time

GNEP ran for **2,000 epochs with batch size 4**. Full-batch NEP used a
**population of 50**. At the end of each GNEP run, its energy, force and
virial RMSEs were lower than the last available NEP values in all nine
paired runs. On GST, the median force RMSE after 7.03 minutes was
159.5 meV/Å for GNEP and 240.1 meV/Å for NEP.

![Energy, force and virial train RMSE by dataset](figures/equal-time.png)

## Time to the NEP result at 10,000 generations

In eight of nine pairs, GNEP reached all three thresholds in the same
training log entry within 2,000 epochs. Carbon missed the virial target.
GNEP logs accumulate errors during the updates in an epoch. These times
refer to the first qualifying log entry.

![Minutes to the first qualifying report and GNEP epoch](figures/first-report.png)

[Fixed training lengths](figures/endpoints.png) · [Batch sizes 1, 2, 4, 16 and 32 at 200 epochs](figures/batches.png)

At 100,000 NEP generations, GNEP still had lower force RMSE in all seven
available pairs. NEP had lower energy RMSE in five of those pairs.

## Training sets and learning curves

| Dataset | Structures | Paired runs with timing | Original data | Training files |
|---|---:|---:|---|---|
| [GST](figures/curves-GST.png) | 2,633 | 2 | Local | — |
| [SbTe](figures/curves-SbTe.png) | 1,477 | 2 | Local | — |
| [Li_ICOF-10n-M](figures/curves-Li_ICOF-10n-M.png) | 1,392 | 1 | [Li et al. (2025)](https://doi.org/10.1016/j.mtphys.2025.101724) | [2025_Li_ICOF-10n-M](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21/2025_Li_ICOF-10n-M) |
| [Carbon](figures/curves-carbon.png) | 4,080 | 1 | [Deringer & Csányi (2017)](https://doi.org/10.1103/PhysRevB.95.094203) | [2022_Fan_C_GAP2017](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21/2022_Fan_C_GAP2017) |
| [Liquid water](figures/curves-water.png) | 1,388 | 2 | [Zhang et al. (2021)](https://doi.org/10.1103/PhysRevLett.126.236001) | [2023_Xu_liquid_water](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21/2023_Xu_liquid_water) |
| [Silica](figures/curves-silica.png) | 2,348 | 1 | [Erhard et al. (2022)](https://doi.org/10.1038/s41524-022-00768-w) | [2023_Liang_SiO2](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21/2023_Liang_SiO2) |

<details>
<summary>Training settings, timing and figure data</summary>

Each pair used the same seed and physical A100-SXM4-80GB. Both builds
used CUDA 12.6.3, GCC 11.4.0 and `-arch=sm_80`.
[Upstream NEP](https://github.com/brucefan1983/GPUMD/commit/f2bf5f2790176898a2c7e64650a11f76b0f1a552)
had the same `src` tree as the [31 December 2026 reference](https://github.com/brucefan1983/GPUMD/commit/ae6bc69e21dad80b39f5b7a023bf143b76cd289b).

| Parameter | GNEP | NEP |
|---|---|---|
| Optimizer | Adam, initial rate 0.001, `energy_shift 1` | SNES, population 50 |
| Main comparison | Batch 4, 2,000 epochs | Full batch, 100,000 generations or 10,000 for water |
| Batch sweep | Separate 200-epoch runs at each batch size | Reference at 10,000 generations |
| Log interval | 1 epoch | 100 generations |
| Seeds | 1234567, 20261219, 42 | 1234567, 20261219 |

Both inputs used `cutoff 6 4`, `n_max 4 4`, `basis_size 8 8`, 30 neurons
and weights of 1, 2 and 0.1 for energy, force and virial. The angular
settings were `l_max 4` in GNEP and `l_max 4 0 0` in NEP.

Runs 1 and 2 use seeds 1234567 and 20261219. The second NEP runs for
Li_ICOF-10n-M, carbon and silica ended at 65,900, 20,500 and 12,400
generations. Their [logs](data/untimed.csv) contribute only to the
[fixed-generation comparison](data/checkpoints.csv). This gives two
seeds per dataset at 10,000 generations. The timing figures use the nine
complete pairs. The per-dataset batch tables use all three GNEP seeds.

[Final GNEP errors](data/final.csv) use the final model's predictions
against the original [training labels](data/sets.csv). Energy counts one
value per structure, force three components per atom and virial six per
labeled structure. Carbon has 356 structures with virial labels. NEP
reports one full training batch. The [curves](data/curves.csv.gz) show
median logged RMSE and median wall time at each epoch or generation.

Timing starts at process launch and includes initialization and output.
[Equal time](data/matched.csv) uses the last NEP report by GNEP exit
(`by`). The first later report is labeled `after`. A blank means that
NEP had not reported yet. [First reports](data/first_report.csv) use
restart file close times without interpolation. The jobs also wrote
predictions for the [retained test indices](data/splits.csv).

</details>

<details>
<summary>Rebuild the plots</summary>

Use Python 3 with NumPy, Matplotlib and a Chinese font such as Noto Sans SC.
The scripts regenerate the comparison tables, PDFs, PNGs and editable SVGs.

```sh
python3 scores.py
python3 atlas.py
python3 atlas.py --zh
```

</details>

# Experiment results

This is the chronological record of substantive JacobianODE experiments. Each entry records the run date, scientific motivation, exact configuration or its saved resolved snapshot, metrics, and plots. Entries are collapsed by default to keep the file navigable.

Generated files under `outputs/` are intentionally not version controlled. Links below resolve in this working copy; the tracked Hydra experiment YAML and launch scripts are the durable rerun specifications. A saved `hydra/.hydra/config.yaml` is the source of truth for a completed run.

## Index

| Date | Experiment | Status |
|---|---|---|
| 2026-08-17–2026-08-20 | Autonomous benchmark reproduction | 75 JacobianODE models trained; Figure 4 panels A–B rendered; quantitative panels C–H incomplete |
| 2026-08-20–2026-08-22 | Forced Duffing with varied initial phases and held-out initial phases | Tuning and 15 final models complete |
| 2026-08-22 | Forced Duffing with one fixed initial phase | Tuning and 15 final models complete |
| 2026-08-22 | Linear forced oscillator with the final Jacobian row fixed to zero | One clean baseline model complete |
| 2026-08-23 | Linear forced oscillator with independent short resets | Coverage diagnostic and one clean final model complete |
| 2026-08-23 | Short-reset linear forced oscillator with 5% physical-state training perturbation | Preflight, one clean final model, and direct 0% comparison complete |
| 2026-08-24 | Matched local augmented-state branching in the linear forced oscillator | Geometry diagnostic and nine matched models complete |
| 2026-08-24–2026-08-25 | Linear periodic oscillator with explicit known forcing input | Five-model parameterization diagnostic complete |
| 2026-08-25 | Linear forced oscillator passive training-data scaling at 0% observation noise | Fifteen models, exposure audit, and common-held-out comparison complete |
| 2026-08-25 | Fixed-budget `x/v/t`-branched linear forced oscillator | One 50,000-batch seed-43 run complete |
| 2026-08-25 | Twelve-period `x/v/t`-branched linear forced oscillator | One 50,000-batch seed-43 run complete |
| 2026-08-25 | Linear forced oscillator with exact sine/cosine phase augmentation | Sanity checks and ten matched five-seed models complete |
| 2026-08-25 | Fourier-forced linear oscillator with raw time versus known periodic phase | Preflight, sanity check, and ten matched five-seed models complete |

<details>
<summary><strong>2026-08-17–2026-08-20 — Autonomous benchmark reproduction</strong></summary>

### Motivation

This experiment reconstructs the autonomous JacobianODE benchmark matrix from the initial paper before extending the method to nonautonomous systems. It uses independent clean held-out trajectories and five model initializations per system/noise cell. The matching NeuralODE matrix has not been run, so no NeuralODE comparison is claimed.

### Exact run specification

- Launch matrix: [`scripts/slurm/train_autonomous_jacobianode.sbatch`](scripts/slurm/train_autonomous_jacobianode.sbatch)
- Generated-data manifest: [`outputs/autonomous_benchmark/data/manifest.json`](outputs/autonomous_benchmark/data/manifest.json)
- Representative resolved configuration: [`outputs/autonomous_benchmark/training/jacobianode/lorenz/noise_0.01/seed_0/hydra/.hydra/config.yaml`](outputs/autonomous_benchmark/training/jacobianode/lorenz/noise_0.01/seed_0/hydra/.hydra/config.yaml)
- Every one of the 75 run directories contains its own `hydra/.hydra/config.yaml` and `hydra/.hydra/overrides.yaml` snapshot.

The exact factorial matrix was:

| Factor | Values |
|---|---|
| Systems | `VanDerPol`, `Lorenz`, `Lorenz96Small` (12D), `Lorenz96n32`, `Lorenz96n64` |
| Observation noise | `0.01`, `0.05`, `0.10` |
| Run numbers / model seeds | `0`–`4` / `42`–`46` |
| Development data | seed `42`; 32 trajectories; 26 train, 6 validation, 0 test |
| Clean held-out data | seed `43`; 8 trajectories; observation noise `0.0` |
| Trajectories | 12 periods, 100 points/period, `Radau`, resampled, process noise `0.0` |
| Windows | length `25`, spacing `1` for development and `10` for held-out evaluation |
| MLP | hidden widths `[256, 1024, 2048, 2048]`, 4 layers, SiLU, dropout `0`, no residuals |
| Optimization | AdamW, learning rate `1e-4`, weight decay `1e-4`, scheduler minimum LR `1e-6`, batch size `16`, gradient clipping `1.0` |
| Training | direct trajectory + loop-closure training; 500 train batches/epoch; 100 validation batches/epoch; gradient accumulation `4`; maximum 1000 epochs; percent-threshold early stopping patience `2` |

Loop-closure weights follow the original experiment table:

| System | 1% noise | 5% noise | 10% noise |
|---|---:|---:|---:|
| Van der Pol | `1e-3` | `1e-4` | `1e-2` |
| Lorenz | `1e-3` | `1e-2` | `1e-2` |
| Lorenz-96 12D | `1e-3` | `1e-3` | `1e-2` |
| Lorenz-96 32D | `1e-2` | `1e-3` | `1e-4` |
| Lorenz-96 64D | `1e-3` | `1e-4` | `1e-3` |

Rerun the complete matrix from the repository root with:

```bash
sbatch scripts/slurm/train_autonomous_jacobianode.sbatch
```

### Metrics

The model matrix contains all 75 expected run directories. Five representative 1%-noise checkpoints were re-audited over 100 validation batches; the exact reports are in [`outputs/autonomous_benchmark/evaluation/criteria_audit/`](outputs/autonomous_benchmark/evaluation/criteria_audit/).

| System (audited seed) | One-step error | Persistence baseline | Jacobian R² | Loop-closure loss | C1 | C2 | C3 |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| Van der Pol (0) | 0.000391 | 0.040874 | 0.992934 | 0.005432 | pass | pass | pass |
| Lorenz (2) | 0.050439 | 0.488380 | 0.955159 | 3.100414 | pass | fail | pass |
| Lorenz-96 12D (4) | 0.003897 | 0.123189 | 0.998215 | 2.624148 | pass | pass | pass |
| Lorenz-96 32D (2) | 0.008298 | 0.121329 | 0.945814 | 15.595052 | pass | fail | pass |
| Lorenz-96 64D (3) | 0.028749 | 0.119291 | 0.775127 | 59.105391 | pass | fail | pass |

Panels A and B are the only completed Figure 4 panels. Panels C–H and the assembled panel are not recorded as results because their required evaluations are incomplete.

### Plots

This plot overlays analytical Lorenz trajectories with 10-step forecasts from the 5%-noise, run-0 JacobianODE model.

![Lorenz 10-step forecasts](outputs/autonomous_benchmark/evaluation/figure4/panels/panel_A.png)

This plot overlays analytical 64-dimensional Lorenz-96 trajectories with 10-step forecasts from the 5%-noise, run-0 JacobianODE model in a three-dimensional projection.

![Lorenz-96 64D 10-step forecasts](outputs/autonomous_benchmark/evaluation/figure4/panels/panel_B.png)

</details>

<details>
<summary><strong>2026-08-20–2026-08-22 — Forced Duffing with varied and held-out initial phases</strong></summary>

### Motivation

This extension augments `(x, v)` with unwrapped time so a nonautonomous vector field can be represented as an autonomous system in `(x, v, t)`. Training initial forcing phases cover `[0, π)`, while a second clean held-out condition starts in `[π, 2π)`; because every trajectory spans 12 forcing periods, the split changes initial phase rather than withholding later phases along the trajectories.

### Exact run specification

- Tracked final config: [`JacobianODE/jacobians/conf/experiment/forced_duffing_final.yaml`](JacobianODE/jacobians/conf/experiment/forced_duffing_final.yaml)
- Tracked tuning config: [`JacobianODE/jacobians/conf/experiment/forced_duffing_tuning.yaml`](JacobianODE/jacobians/conf/experiment/forced_duffing_tuning.yaml)
- Final launcher: [`scripts/slurm/run_forced_duffing_final.sbatch`](scripts/slurm/run_forced_duffing_final.sbatch)
- Representative resolved final config: [`outputs/nonautonomous_duffing/final/noise_0.01/seed_0/hydra/.hydra/config.yaml`](outputs/nonautonomous_duffing/final/noise_0.01/seed_0/hydra/.hydra/config.yaml)
- Complete run manifest: [`outputs/nonautonomous_duffing/final/manifest.json`](outputs/nonautonomous_duffing/final/manifest.json)
- Jacobian-entry plot exporter: [`scripts/export_jacobian_entry_plots.py`](scripts/export_jacobian_entry_plots.py)
- All per-run and ensemble plot paths: [`outputs/jacobian_entry_plots_manifest.json`](outputs/jacobian_entry_plots_manifest.json)

| Factor | Exact value |
|---|---|
| Equation | `x' = v`; `v' = -0.2v + x - x³ + 0.3 cos(1.2t)`; `t' = 1` |
| Integrator/data | `dt=0.005`; 12 periods; 100 points/period; `Radau`; 32 development trajectories; process noise `0` |
| Initial states | uniform `x∈[-1.5,1.5]`, `v∈[-0.5,0.5]`; initial phase uniform on `[0,π)` |
| Split | seed `42`; 26 train, 6 validation, 0 test; clean seed-`43` held-out sets with 8 trajectories each |
| Observation noise | `0.01`, `0.05`, `0.1` on the development trajectories |
| Tuning | seed/run `0`; λ grid `{0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10}`; selection by C1/C2/C3 then lowest validation trajectory loss |
| Selected λ | `1e-4` at noise `0.01`; `1` at noise `0.05`; `1` at noise `0.1` |
| Final models | run numbers `0`–`4`, corresponding initialization seeds `42`–`46`, for every noise level |
| Evaluation | ordinary initial phase `[0,π)` and held-out initial phase `[π,2π)`; 8 clean seed-`43` trajectories per condition; window length `25`, spacing `10` |
| Model/training | Same MLP and optimizer settings as the autonomous entry; time augmentation order `[x,v,t]`; direct and loop-closure training enabled; final Jacobian row learned |

Rerun a final cell with the values from the table, for example:

```bash
python -m JacobianODE.jacobians.run_jacobians +experiment=forced_duffing_final data.postprocessing.obs_noise=0.01 training.run_number=0 training.lightning.loop_closure_weight=0.0001
```

Regenerate every analytical-versus-estimated Jacobian-entry grid from the saved checkpoints with:

```bash
python scripts/export_jacobian_entry_plots.py --device cpu --batch-size 1200 --trajectory-count 1
```

### Metrics

The complete 30-row, 37-metric final matrix is in [`outputs/nonautonomous_duffing/final/metrics.csv`](outputs/nonautonomous_duffing/final/metrics.csv); every run's unaggregated metrics and W&B identity are in its `results.json`. Values below are mean ± sample SD across five model initializations.

| Noise | Condition | Physical free-run MSE | Physical R² | Full Jacobian NRMSE | Physical-block NRMSE | Time-column NRMSE | Forcing-entry correlation |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.01 | ordinary | 0.01548 ± 0.00289 | 0.96304 ± 0.00691 | 1.551 ± 0.139 | 1.540 ± 0.136 | 1.193 ± 0.081 | 0.0457 ± 0.0155 |
| 0.01 | held-out phase | 0.01681 ± 0.00302 | 0.95915 ± 0.00726 | 1.588 ± 0.145 | 1.578 ± 0.142 | 1.170 ± 0.089 | 0.0700 ± 0.0318 |
| 0.05 | ordinary | 0.05676 ± 0.00074 | 0.86551 ± 0.00175 | 8.614 ± 0.244 | 7.945 ± 0.286 | 2.196 ± 0.543 | 0.1698 ± 0.0089 |
| 0.05 | held-out phase | 0.06075 ± 0.00072 | 0.85344 ± 0.00173 | 9.005 ± 0.249 | 8.295 ± 0.295 | 2.295 ± 0.603 | 0.1480 ± 0.0089 |
| 0.10 | ordinary | 0.06017 ± 0.00061 | 0.85739 ± 0.00147 | 12.603 ± 0.204 | 9.913 ± 0.239 | 3.486 ± 1.34 | 0.1725 ± 0.0112 |
| 0.10 | held-out phase | 0.06438 ± 0.00048 | 0.84462 ± 0.00119 | 13.292 ± 0.190 | 10.417 ± 0.229 | 3.655 ± 1.45 | 0.1496 ± 0.0107 |

### Plots

This plot shows three clean ordinary-held-out Duffing trajectories for `x`, `v`, and the known periodic drive over augmented time; the same file was generated for all 15 models.

![Ordinary held-out Duffing trajectories](outputs/nonautonomous_duffing/final/noise_0.01/seed_0/diagnostics/ordinary_heldout.png)

This plot shows three clean held-out-initial-phase Duffing trajectories for `x`, `v`, and the known periodic drive over augmented time; the same file was generated for all 15 models.

![Held-out-initial-phase Duffing trajectories](outputs/nonautonomous_duffing/final/noise_0.01/seed_0/diagnostics/heldout_phase.png)

This plot compares true and predicted one-period free runs after a 15-point warm-up for the best run at each observation-noise level, for one ordinary and one held-out-phase trajectory.

![Best-per-noise Duffing long rollouts](outputs/nonautonomous_duffing/final/trajectory_report/long_rollout_best_per_noise.png)

Each Jacobian grid below plots all nine analytical entries in black and the five-run estimated mean and range in orange along clean held-out trajectory 0; each panel reports the mean and sample SD of the five run RMSEs on that trajectory. The manifest linked above also indexes the 30 corresponding individual-run grids.

This grid compares all nine Jacobian entries for the ordinary held-out condition at observation noise `0.01`.

![Duffing ordinary held-out Jacobian entries at 1% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.01/ordinary_heldout_ensemble.png)

This grid compares all nine Jacobian entries for the held-out-initial-phase condition at observation noise `0.01`.

![Duffing held-out-phase Jacobian entries at 1% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.01/heldout_phase_ensemble.png)

This grid compares all nine Jacobian entries for the ordinary held-out condition at observation noise `0.05`.

![Duffing ordinary held-out Jacobian entries at 5% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.05/ordinary_heldout_ensemble.png)

This grid compares all nine Jacobian entries for the held-out-initial-phase condition at observation noise `0.05`.

![Duffing held-out-phase Jacobian entries at 5% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.05/heldout_phase_ensemble.png)

This grid compares all nine Jacobian entries for the ordinary held-out condition at observation noise `0.1`.

![Duffing ordinary held-out Jacobian entries at 10% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.1/ordinary_heldout_ensemble.png)

This grid compares all nine Jacobian entries for the held-out-initial-phase condition at observation noise `0.1`.

![Duffing held-out-phase Jacobian entries at 10% noise](outputs/nonautonomous_duffing/final/jacobian_entry_plots/noise_0.1/heldout_phase_ensemble.png)

</details>

<details>
<summary><strong>2026-08-22 — Forced Duffing with one fixed initial phase</strong></summary>

### Motivation

This experiment removes variability in forcing phase at trajectory initialization by setting every development trajectory to `t=0`, and it narrows the initial-state distribution to a normal distribution centered at the origin. This makes the trajectory-learning problem more homogeneous, but gives the model less independent state variation at a fixed forcing phase for identifying the time-dependent Jacobian column.

### Exact run specification

- Tracked final config: [`JacobianODE/jacobians/conf/experiment/forced_duffing_paper_final.yaml`](JacobianODE/jacobians/conf/experiment/forced_duffing_paper_final.yaml)
- Tracked tuning config: [`JacobianODE/jacobians/conf/experiment/forced_duffing_paper_tuning.yaml`](JacobianODE/jacobians/conf/experiment/forced_duffing_paper_tuning.yaml)
- Final launcher: [`scripts/slurm/run_forced_duffing_paper_final.sbatch`](scripts/slurm/run_forced_duffing_paper_final.sbatch)
- Representative resolved final config: [`outputs/nonautonomous_duffing_paper_match/final/noise_0.01/seed_0/hydra/.hydra/config.yaml`](outputs/nonautonomous_duffing_paper_match/final/noise_0.01/seed_0/hydra/.hydra/config.yaml)
- Complete run manifest: [`outputs/nonautonomous_duffing_paper_match/final/manifest.json`](outputs/nonautonomous_duffing_paper_match/final/manifest.json)
- Jacobian-entry plot exporter: [`scripts/export_jacobian_entry_plots.py`](scripts/export_jacobian_entry_plots.py)
- All per-run and ensemble plot paths: [`outputs/jacobian_entry_plots_manifest.json`](outputs/jacobian_entry_plots_manifest.json)

All equation, solver, split, window, MLP, optimizer, and early-stopping settings match the preceding Duffing entry except for these exact changes:

| Factor | Exact value |
|---|---|
| Development initial states | independent normal `x,v ~ N(0, 0.2²)` |
| Initial time/phase | `t=0.0` for every trajectory |
| Observation noise application | noise scaled and applied only to physical indices `[0,1]`, not augmented time |
| Held-out evaluation | one clean seed-`43` set of 8 trajectories, with the same fixed initial time |
| Selected λ | `0` at noise `0.01`; `1e-6` at noise `0.05`; `1e-6` at noise `0.1` |
| Final models | run numbers `0`–`4`, initialization seeds `42`–`46`, at each noise level |

Rerun a final cell with the values from the table, for example:

```bash
python -m JacobianODE.jacobians.run_jacobians +experiment=forced_duffing_paper_final data.postprocessing.obs_noise=0.01 training.run_number=0 training.lightning.loop_closure_weight=0
```

Regenerate every analytical-versus-estimated Jacobian-entry grid from the saved checkpoints with:

```bash
python scripts/export_jacobian_entry_plots.py --device cpu --batch-size 1200 --trajectory-count 1
```

### Metrics

The complete 15-row, 37-metric final matrix is in [`outputs/nonautonomous_duffing_paper_match/final/metrics.csv`](outputs/nonautonomous_duffing_paper_match/final/metrics.csv); every run's unaggregated metrics and W&B identity are in its `results.json`. Values below are mean ± sample SD across five model initializations.

| Noise | Physical free-run MSE | Physical R² | Full Jacobian NRMSE | Physical-block NRMSE | Time-column NRMSE | Forcing-entry correlation |
|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 0.001357 ± 0.00183 | 0.99650 ± 0.00474 | 0.3349 ± 0.231 | 0.3125 ± 0.241 | 0.9973 ± 0.043 | 0.1635 ± 0.029 |
| 0.05 | 0.002292 ± 0.00217 | 0.99410 ± 0.00557 | 0.4510 ± 0.276 | 0.4340 ± 0.288 | 1.0245 ± 0.045 | 0.1402 ± 0.062 |
| 0.10 | 0.001669 ± 0.00174 | 0.99560 ± 0.00455 | 0.9412 ± 0.128 | 0.9059 ± 0.115 | 2.5052 ± 0.825 | 0.2377 ± 0.037 |

### Plots

This plot shows three clean fixed-initial-phase Duffing trajectories for `x`, `v`, and the known periodic drive over augmented time; all 15 generated copies are byte-identical.

![Fixed-initial-phase Duffing held-out trajectories](outputs/nonautonomous_duffing_paper_match/final/noise_0.01/seed_0/diagnostics/clean_heldout.png)

Each Jacobian grid below plots all nine analytical entries in black and the five-run estimated mean and range in orange along clean held-out trajectory 0; each panel reports the mean and sample SD of the five run RMSEs on that trajectory. The manifest linked above also indexes the 15 corresponding individual-run grids.

This grid compares all nine fixed-initial-phase Duffing Jacobian entries at observation noise `0.01`.

![Fixed-phase Duffing Jacobian entries at 1% noise](outputs/nonautonomous_duffing_paper_match/final/jacobian_entry_plots/noise_0.01/clean_heldout_ensemble.png)

This grid compares all nine fixed-initial-phase Duffing Jacobian entries at observation noise `0.05`.

![Fixed-phase Duffing Jacobian entries at 5% noise](outputs/nonautonomous_duffing_paper_match/final/jacobian_entry_plots/noise_0.05/clean_heldout_ensemble.png)

This grid compares all nine fixed-initial-phase Duffing Jacobian entries at observation noise `0.1`.

![Fixed-phase Duffing Jacobian entries at 10% noise](outputs/nonautonomous_duffing_paper_match/final/jacobian_entry_plots/noise_0.1/clean_heldout_ensemble.png)

</details>

<details>
<summary><strong>2026-08-22 — Linear forced oscillator with the final Jacobian row fixed to zero</strong></summary>

### Motivation

The nonlinear Duffing results confound learning the physical dynamics with learning the time-augmentation structure, so this experiment uses a linear forced oscillator whose true Jacobian is known exactly. The MLP option `zero_final_jacobian_row=true` enforces the known Jacobian row for `t'=1`, reducing the learned output to the physical rows while leaving the time-dependent forcing column to be identified from data.

### Exact run specification

- Tracked config: [`JacobianODE/jacobians/conf/experiment/linear_forced_baseline.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_baseline.yaml)
- Launcher: [`scripts/slurm/run_linear_forced_baseline.sbatch`](scripts/slurm/run_linear_forced_baseline.sbatch)
- Resolved config: [`outputs/linear_forced_oscillator/baseline/seed_0/hydra/.hydra/config.yaml`](outputs/linear_forced_oscillator/baseline/seed_0/hydra/.hydra/config.yaml)
- Unaggregated results and W&B identity: [`outputs/linear_forced_oscillator/baseline/seed_0/results.json`](outputs/linear_forced_oscillator/baseline/seed_0/results.json)
- Jacobian-entry plot exporter: [`scripts/export_jacobian_entry_plots.py`](scripts/export_jacobian_entry_plots.py)
- Generated plot manifest: [`outputs/jacobian_entry_plots_manifest.json`](outputs/jacobian_entry_plots_manifest.json)

| Factor | Exact value |
|---|---|
| Equation | `x'=v`; `v'=-x-0.2v+0.3cos(1.2t)`; `t'=1`; `dt=0.005` |
| Development data | seed `42`; 32 trajectories; `x,v ~ N(0,0.2²)`; fixed `t=0`; 12 periods; 100 points/period; `Radau`; 26/6/0 split |
| Noise | process `0.0`; observation `0.0` |
| Held-out data | seed `43`; 8 independent clean trajectories; spacing `10` |
| Model | widths `[256,1024,2048,2048]`; SiLU; `zero_final_jacobian_row=true` |
| Training | run `0` / initialization seed `42`; direct + loop closure; λ=`1e-4`; all remaining optimizer/trainer settings match the resolved config linked above |

Rerun with:

```bash
python -m JacobianODE.jacobians.run_jacobians +experiment=linear_forced_baseline
```

Regenerate the analytical-versus-estimated Jacobian-entry grid from the saved checkpoint with:

```bash
python scripts/export_jacobian_entry_plots.py --device cpu --batch-size 1200 --trajectory-count 1
```

### Metrics

| Metric | Value |
|---|---:|
| Physical free-run MSE | 1.00106e-5 |
| Physical one-step MSE | 3.18429e-7 |
| Physical trajectory R² | 0.999790 |
| Full Jacobian MSE / NRMSE / R² | 0.031527 / 0.367169 / 0.864902 |
| Physical-block MSE / NRMSE / R² | 0.055482 / 0.329832 / 0.890675 |
| Time-column MSE / NRMSE / R² | 0.030909 / 0.977123 / 0.045230 |
| Forcing-entry correlation / amplitude ratio | 0.217697 / 0.246674 |
| Final-row maximum absolute value | 0.0 |

### Plots

This plot compares three clean held-out trajectories in `x`, `v`, and the known periodic forcing as functions of augmented time.

![Linear forced oscillator held-out trajectories](outputs/linear_forced_oscillator/baseline/seed_0/diagnostics/clean_heldout.png)

This plot compares the true and predicted time-column Jacobian entries along a held-out trajectory and across all held-out samples binned by forcing phase.

![Linear forced oscillator time-column Jacobian](outputs/linear_forced_oscillator/baseline/seed_0/diagnostics/clean_heldout_time_jacobian.png)

This grid overlays the analytical and estimated values of all nine augmented linear-oscillator Jacobian entries along clean held-out trajectory 0, with panel RMSE computed on that trajectory.

![Linear forced oscillator all Jacobian entries](outputs/linear_forced_oscillator/baseline/seed_0/diagnostics/jacobian_entries/clean_heldout.png)

</details>

<details>
<summary><strong>2026-08-23 — Linear forced oscillator with independent short resets</strong></summary>

### Motivation

The fixed-phase long trajectories visit a narrow, correlated set of physical states at each forcing phase, which can permit accurate trajectory interpolation without identifying the true time-dependent Jacobian column. This sampling experiment replaces the training trajectories with many one-period trajectories independently reset across state and forcing phase, while preserving the baseline's total number of training time points and its unchanged seed-42 validation and seed-43 held-out sets.

### Exact run specification

- Tracked config: [`JacobianODE/jacobians/conf/experiment/linear_forced_short_resets.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_short_resets.yaml)
- Launcher: [`scripts/slurm/run_linear_forced_short_resets.sbatch`](scripts/slurm/run_linear_forced_short_resets.sbatch)
- Coverage script: [`scripts/diagnose_linear_forced_coverage.py`](scripts/diagnose_linear_forced_coverage.py)
- Exact coverage measurements: [`outputs/linear_forced_oscillator/short_resets/coverage/coverage.json`](outputs/linear_forced_oscillator/short_resets/coverage/coverage.json)
- Resolved training config: [`outputs/linear_forced_oscillator/short_resets/seed_0/hydra/.hydra/config.yaml`](outputs/linear_forced_oscillator/short_resets/seed_0/hydra/.hydra/config.yaml)
- Unaggregated results and authoritative W&B run `k2b6ujc2`: [`outputs/linear_forced_oscillator/short_resets/seed_0/results.json`](outputs/linear_forced_oscillator/short_resets/seed_0/results.json)
- Jacobian-entry plot exporter: [`scripts/export_jacobian_entry_plots.py`](scripts/export_jacobian_entry_plots.py)
- Generated plot manifest: [`outputs/jacobian_entry_plots_manifest.json`](outputs/jacobian_entry_plots_manifest.json)

This config inherits the complete linear baseline config above and changes only the training sampler and output directories:

| Factor | Exact value |
|---|---|
| Sampling | 312 independent training trajectories × 1 period × 100 points |
| Initial physical state | uniform `x,v∈[-1,1]` |
| Initial phase | uniform on `[0,2π)` (`initial_time=null`) |
| Initial cycle | discrete uniform selection from cycles `0`–`11`, preserving coverage over the baseline's 12-period time span |
| Total training points | 31,200, exactly matching the 26 × 1,200 baseline training points |
| Validation/held-out | unchanged baseline seed-42 validation split and clean seed-43 held-out set |
| Model/training | inherited unchanged, including `zero_final_jacobian_row=true`, λ=`1e-4`, and initialization seed `42` |

Rerun the coverage diagnostic with:

```bash
python scripts/diagnose_linear_forced_coverage.py
```

Rerun model training with:

```bash
python -m JacobianODE.jacobians.run_jacobians +experiment=linear_forced_short_resets
```

Regenerate all analytical-versus-estimated Jacobian-entry grids, including this run, from the saved checkpoints with:

```bash
python scripts/export_jacobian_entry_plots.py --device cpu --batch-size 1200 --trajectory-count 1
```

### Metrics

The final clean held-out evaluation used the seed-43 trajectories and W&B run `k2b6ujc2`.

| Final-model metric | Value |
|---|---:|
| Physical free-run MSE | 8.68960e-4 |
| Physical one-step MSE | 2.85239e-5 |
| Physical trajectory R² | 0.985572 |
| Full Jacobian MSE / NRMSE / R² | 0.013422 / 0.239539 / 0.942499 |
| Physical-block MSE / NRMSE / R² | 0.013360 / 0.161850 / 0.973675 |
| Time-column MSE / NRMSE / R² | 0.033681 / 1.015466 / -0.031176 |
| Forcing-entry correlation / amplitude ratio | 0.039966 / 0.085686 |
| Final-row maximum absolute value | 0.0 |

The data-coverage measurements for the two samplers are:

| Coverage metric | Baseline long trajectories | Independent short resets | Short-reset / baseline |
|---|---:|---:|---:|
| Total training points | 31,200 | 31,200 | 1.000 |
| Median within-phase std(`x`) | 0.125863 | 0.487532 | 3.874 |
| Median within-phase std(`v`) | 0.129660 | 0.465121 | 3.587 |
| Minimum within-phase std(`x`) | 0.081119 | 0.452379 | — |
| Minimum within-phase std(`v`) | 0.099724 | 0.445797 | — |
| Initial `x`–`v` correlation | 0.323866 | 0.056799 | — |

### Plots

This plot compares the within-bin standard deviation of training `x` and `v` in 24 equal 15-degree forcing-phase bins for the baseline and short-reset samplers.

![Linear oscillator phase-conditioned state coverage](outputs/linear_forced_oscillator/short_resets/coverage/coverage.png)

This plot compares three clean held-out trajectories in `x`, `v`, and the known periodic forcing for the trained short-reset model's evaluation set.

![Short-reset linear oscillator held-out trajectories](outputs/linear_forced_oscillator/short_resets/seed_0/diagnostics/clean_heldout.png)

This plot compares the analytical and estimated time-column Jacobian entries along a clean held-out trajectory and across held-out samples binned by forcing phase.

![Short-reset linear oscillator time-column Jacobian](outputs/linear_forced_oscillator/short_resets/seed_0/diagnostics/clean_heldout_time_jacobian.png)

This grid overlays the analytical and estimated values of all nine augmented Jacobian entries along clean held-out trajectory 0, with panel RMSE computed on that trajectory.

![Short-reset linear oscillator all Jacobian entries](outputs/linear_forced_oscillator/short_resets/seed_0/diagnostics/jacobian_entries/clean_heldout.png)

</details>

<details>
<summary><strong>2026-08-23 — Short-reset linear forced oscillator with 5% physical-state training perturbation</strong></summary>

### Motivation

The 0% independent-short-reset model recovered `J[v,x]` well but left `J[v,v]` near zero and did not identify the oscillatory `J[v,t]`. This single-condition experiment keeps that completed sampler and all model, loss, optimization, stopping, and clean-evaluation settings fixed, and adds only 5% i.i.d. Gaussian perturbations to physical training inputs `(x,v)` immediately before trajectory generation. The clean trajectory remains the label, augmented `t` and `dt` are unchanged, and the separate loop-closure path receives the original batch.

### Exact run specification

- Tracked config: [`JacobianODE/jacobians/conf/experiment/linear_forced_short_resets_training_noise.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_short_resets_training_noise.yaml)
- Slurm launcher: [`scripts/slurm/run_linear_forced_short_resets_training_noise.sbatch`](scripts/slurm/run_linear_forced_short_resets_training_noise.sbatch)
- Preflight script: [`scripts/diagnose_linear_forced_training_perturbation.py`](scripts/diagnose_linear_forced_training_perturbation.py)
- Exact preflight results: [`outputs/linear_forced_oscillator/short_resets_training_noise_0.05/diagnostics/training_perturbation_preflight.json`](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/diagnostics/training_perturbation_preflight.json)
- Resolved training config and sole Hydra override: [`config.yaml`](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/seed_0/hydra/.hydra/config.yaml), [`overrides.yaml`](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/seed_0/hydra/.hydra/overrides.yaml)
- Unaggregated clean held-out results and authoritative W&B run `wzwq5pq3`: [`results.json`](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/seed_0/results.json)
- Direct checkpoint-level comparison against 0% W&B run `k2b6ujc2`: [`comparison_vs_0.00.json`](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/comparison_vs_0.00.json)
- Comparison exporter: [`scripts/compare_linear_forced_training_perturbation.py`](scripts/compare_linear_forced_training_perturbation.py)
- Slurm job `21057967`: completed on `ou_bcs_high` in `00:18:58`, exit code `0`; selected checkpoint `epoch=8-step=1125.ckpt`; inherited stopping rule ended training at zero-indexed epoch `21`

| Factor | Exact value |
|---|---|
| Nominal training perturbation | `0.05` i.i.d. Gaussian |
| Scale convention | `0.05 × mean(||(x,v)||₂) / sqrt(2)` over the short-reset training signal |
| Effective absolute standard deviation | `0.023870059394982684` |
| Perturbed coordinates | physical indices `[0,1]` only |
| Unchanged coordinates | augmented time index `2` bit-for-bit; `dt=0.052403547182481955` unchanged |
| Permanent/process/observation noise | all `0.0` |
| Loop closure | unchanged clean batch; no additional perturbation |
| Data/model/training/evaluation | inherited unchanged from `linear_forced_short_resets`, including seed-42 split, seed-43 held-out data, raw `t`, 312 one-period resets, architecture, structural final zero row, λ=`1e-4`, teacher forcing, optimizer, scheduler, batches, and stopping criteria |

The real cached-data preflight passed every required check. Empirical perturbation standard deviations in one deterministic training batch were `0.0234422` for `x` and `0.0242414` for `v`; their empirical correlation was `0.0717`. Validation and held-out inputs were unchanged, and the loop-loss spy received the clean batch rather than the perturbed trajectory input.

Rerun the preflight with:

```bash
python scripts/diagnose_linear_forced_training_perturbation.py
```

Rerun the single training condition with:

```bash
python -m JacobianODE.jacobians.run_jacobians +experiment=linear_forced_short_resets_training_noise
```

Regenerate the direct comparison and 3×3 plot with:

```bash
python scripts/compare_linear_forced_training_perturbation.py
python scripts/export_jacobian_entry_plots.py --families linear_short_resets_training_noise --device cpu --batch-size 1200 --trajectory-count 1
```

### Metrics and direct 0% comparison

The Jacobian table below evaluates both authoritative checkpoints with the same clean seed-43 held-out windows. Values differ only at insignificant loader-aggregation precision from the new run's post-fit `results.json`.

| Constant entry | Truth | 0% predicted mean | 0% RMSE | 5% predicted mean | 5% RMSE |
|---|---:|---:|---:|---:|---:|
| `J[x,x]` | 0 | 0.004458 | 0.005843 | -0.028304 | 0.028736 |
| `J[x,v]` | 1 | 0.975427 | 0.059633 | 0.944951 | 0.075204 |
| `J[x,t]` | 0 | 0.001315 | 0.004748 | 0.019856 | 0.022464 |
| `J[v,x]` | -1 | -0.989060 | 0.062799 | -1.094676 | 0.109589 |
| `J[v,v]` | -0.2 | 0.013640 | 0.214222 | -0.015619 | 0.187056 |

`J[v,v]` moved in the correct direction, reducing RMSE by about 12.7%, but its mean remains much closer to zero than to `-0.2`; this is a modest improvement, not recovery. `J[v,x]` retains the correct sign and approximate magnitude but becomes less accurate, with RMSE increasing from `0.0628` to `0.1096`. The other constant entries also become less accurate.

| Oscillatory forcing metric for `J[v,t]` | 0% | 5% |
|---|---:|---:|
| RMSE | 0.259498 | 0.257065 |
| Correlation | 0.039944 | 0.040876 |
| Amplitude ratio | 0.085729 | 0.074642 |
| R² | -0.030836 | -0.011597 |

The forcing-entry RMSE changes by less than 1%, correlation remains near zero, and the already-small amplitude ratio decreases. The estimated curve does not acquire the analytical oscillatory structure.

| Trajectory metric | 0% | 5% |
|---|---:|---:|
| Physical free-run MSE | 8.68960e-4 | 5.45808e-4 |
| Physical one-step MSE | 2.85239e-5 | 1.80551e-5 |
| Physical trajectory R² | 0.985572 | 0.990802 |
| Physical MASE | 0.731655 | 0.600295 |
| Full-state free-run MSE | 5.79307e-4 | 3.63872e-4 |
| Full-state one-step MSE | 1.90159e-5 | 1.20368e-5 |
| Full-state trajectory R² | 0.999883 | 0.999915 |
| Full-state MASE | 0.352070 | 0.287718 |
| Full-state SMAPE | 5.93364 | 5.30659 |
| Physical persistence MSE | 8.54037e-4 | 8.54037e-4 |
| Full-state persistence MSE | 1.48474e-3 | 1.48474e-3 |

Trajectory prediction remains strong and improves: physical free-run and one-step MSE decrease by about 37%, and physical R² rises to `0.990802`.

| Aggregate Jacobian metric | 0% | 5% |
|---|---:|---:|
| Full MSE / NRMSE / R² | 0.013421 / 0.239525 / 0.942506 | 0.013341 / 0.238811 / 0.942848 |
| Physical-block MSE / NRMSE / R² | 0.013356 / 0.161829 / 0.973682 | 0.013370 / 0.161914 / 0.973655 |
| Time-column MSE / NRMSE / R² | 0.033681 / 1.015466 / -0.031176 | 0.033294 / 1.009610 / -0.019317 |
| Final-row maximum absolute value | 0.0 | 0.0 |

### Plots

The clean held-out trajectory image is byte-identical to the 0% short-reset image, confirming that evaluation data did not change.

This plot compares the analytical and estimated time-column entries along a clean held-out trajectory and across all clean held-out samples by forcing phase; `J[v,t]` remains a low-amplitude nonperiodic estimate.

![5% training-perturbation time-column Jacobian](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/seed_0/diagnostics/clean_heldout_time_jacobian.png)

This 3×3 grid overlays every analytical and estimated augmented Jacobian entry along the same clean held-out trajectory used for the 0% short-reset figure.

![5% training-perturbation all Jacobian entries](outputs/linear_forced_oscillator/short_resets_training_noise_0.05/seed_0/diagnostics/jacobian_entries/clean_heldout.png)

### Conclusion

Five-percent physical-state training perturbation does not solve Jacobian identifiability in this condition. It modestly moves `J[v,v]` toward `-0.2` and improves trajectory prediction, but it does not recover oscillatory `J[v,t]`, and it degrades the already-good `J[v,x]` estimate. No additional noise level, periodic encoding, sampler change, architecture change, or loss modification was run.

</details>

<details>
<summary><strong>2026-08-24 — Matched local augmented-state branching in the linear forced oscillator</strong></summary>

### Motivation

This experiment tests whether poor local directional coverage primarily explains the remaining augmented-Jacobian failure. It compares ordinary independent short trajectories with controlled branches around common anchors in the physical directions and with otherwise identical branches that also perturb the true initial time/forcing phase. The preceding independent-short-reset code sampled unrelated initial conditions, and the 5% experiment added Gaussian input noise with clean targets; neither formed paired branches around common anchors. The `x/v` condition is therefore a new controlled dataset.

### Exact run specification

- Configurations: [`passive`](JacobianODE/jacobians/conf/experiment/linear_forced_geometry_passive.yaml), [`x/v`](JacobianODE/jacobians/conf/experiment/linear_forced_geometry_xv.yaml), and [`x/v/t`](JacobianODE/jacobians/conf/experiment/linear_forced_geometry_xvt.yaml)
- Launcher: [`scripts/slurm/run_linear_forced_local_geometry.sbatch`](scripts/slurm/run_linear_forced_local_geometry.sbatch)
- Geometry analysis: [`script`](scripts/diagnose_linear_forced_local_geometry.py) and [`raw results`](outputs/linear_forced_oscillator/geometry/geometry_diagnostic.json)
- Held-out comparison: [`script`](scripts/compare_linear_forced_local_geometry.py), [`JSON`](outputs/linear_forced_oscillator/geometry/comparison.json), and [`CSV`](outputs/linear_forced_oscillator/geometry/comparison.csv)
- Representative resolved configurations: [`passive`](outputs/linear_forced_oscillator/geometry/passive/seed_0/hydra/.hydra/config.yaml), [`x/v`](outputs/linear_forced_oscillator/geometry/xv/seed_0/hydra/.hydra/config.yaml), and [`x/v/t`](outputs/linear_forced_oscillator/geometry/xvt/seed_0/hydra/.hydra/config.yaml)

All conditions use the same oscillator and forcing, clean seed-43 held-out system, architecture, optimizer and schedule, objective and loop closure, observation-noise treatment, length-25 windows, and three model seeds. The final augmented Jacobian row remains fixed to zero by construction. No hyperparameter search or condition-specific learning change was made.

| Data factor | Passive | `x/v` | `x/v/t` |
|---|---:|---:|---:|
| Construction | 300 independent resets | 60 common anchors × 5 variants | Same 60 anchors × 7 variants |
| Variants | ordinary | anchor, `x±`, `v±` | anchor, `x±`, `v±`, `t±` |
| Generated trajectories | 300 | 300 | 420 |
| Raw adjacent transitions | 29,700 | 29,700 | 41,580 |
| Selected windows / within-window transitions | 22,500 / 540,000 | 22,500 / 540,000 | 22,500 / 540,000 |
| Available / used train batches per epoch | 1,407 / 500 | 1,407 / 500 | 1,407 / 500 |

Deterministic balanced window subsampling matches the actual training sample budget despite the larger complete `x/v/t` pool. One scale sanity check, not a sweep, selected `epsilon_x=0.027` (5.056% of anchor `x` standard deviation), `epsilon_v=0.028` (5.065% of anchor `v` standard deviation), and `epsilon_t=0.2617993878` (5% of a forcing period, or `pi/10` phase). The `t±` states are integrated through the RHS at their perturbed time, so forcing genuinely changes; the corresponding central-difference attenuation is only `0.983632`.

Rerun from the repository root with:

```bash
sbatch scripts/slurm/run_linear_forced_local_geometry.sbatch
python scripts/diagnose_linear_forced_local_geometry.py
python scripts/compare_linear_forced_local_geometry.py --device cpu
```

The initial array job `21065669` was interrupted after a concurrent edit introduced a syntax error. Retry `21066763` completed eight required cells, and `21160297_0` completed the missing `x/v/t` seed 0. Redundant queued comparison job `21160312` was cancelled after local aggregation completed. No incomplete result is included.

| Geometry | Seeds / W&B runs | Selected checkpoint epochs | Completed epochs |
|---|---|---|---|
| Passive | `42–44` / `9xkf01gi`, `i6xzxu94`, `yja4bamn` | 5, 7, 7 | not logged, 12, 10 |
| `x/v` | `42–44` / `vuk82t4h`, `iyh2ywsg`, `ziabmx2c` | 0, 20, 0 | 3, 23, 3 |
| `x/v/t` | `42–44` / `1idvf10t`, `35oypc27`, `1m4boi0n` | 2, 21, 3 | 5, 32, 5 |

The unchanged early-stopping rule produced these variable durations; training was not extended or tuned after observing condition outcomes.

### Geometry diagnostic

Nearby-state displacements were normalized by empirical augmented-state scales, assembled around each anchor, and decomposed by SVD (radius `0.1`, at most 128 neighbors). Controlled-start spectra use only deliberately constructed anchor displacements.

| Geometry | Median local singular values | `s3/s1` | Controlled-start singular values | Rank |
|---|---|---:|---|---:|
| Passive | `[0.064897, 0, 0]` | 0 | `[0, 0, 0]` | 0 |
| `x/v` | `[0.052239, 0.034109, 0.001326]` | 0.027856 | `[0.076146, 0.073451, 0]` | 2 |
| `x/v/t` | `[0.052310, 0.028231, 0.008899]` | 0.172400 | `[0.076146, 0.073451, 0.022253]` | 3 |

This plot shows the computed local singular-value spectra and conditioning statistics for the three datasets.

![Local augmented-state geometry diagnostic](outputs/linear_forced_oscillator/geometry/geometry_diagnostic.png)

The intended manipulation succeeded: physical branching spans two controlled directions, while adding time branches produces full controlled rank and substantially increases the weakest normalized local singular value.

### Common clean held-out evaluation

All nine models were evaluated on identical clean seed-43 held-out arrays. Values are mean ± sample standard deviation over three model initializations; physical trajectory R² is a sanity check.

| Training geometry | Trajectory R² | Physical block RMSE / R² | Time column RMSE / R² | Full Jacobian RMSE / R² | Final row |
|---|---:|---:|---:|---:|---:|
| Passive | 0.991188 ± 0.001203 | 0.111732 ± 0.004450 / 0.975375 ± 0.001938 | 0.182775 ± 0.000722 / -0.022793 ± 0.008072 | 0.113912 ± 0.001794 / 0.944402 ± 0.001743 | 0 exactly |
| `x/v` | 0.990673 ± 0.002014 | 0.136232 ± 0.017376 / 0.963033 ± 0.009094 | 0.181740 ± 0.003620 / -0.011493 ± 0.040071 | 0.125053 ± 0.007895 / 0.932828 ± 0.008412 | 0 exactly |
| `x/v/t` | 0.992111 ± 0.002526 | 0.142655 ± 0.006494 / 0.959845 ± 0.003616 | 0.183372 ± 0.006829 / -0.030420 ± 0.076853 | 0.128544 ± 0.004368 / 0.929159 ± 0.004838 | 0 exactly |

| Entry RMSE | Passive | `x/v` | `x/v/t` |
|---|---:|---:|---:|
| `J[x,x]` | 0.009072 ± 0.004387 | 0.010154 ± 0.002981 | 0.011303 ± 0.004086 |
| `J[x,v]` | 0.056951 ± 0.003094 | 0.077325 ± 0.026725 | 0.059717 ± 0.010345 |
| `J[x,t]` | 0.006082 ± 0.004383 | 0.011945 ± 0.002111 | 0.011141 ± 0.006454 |
| `J[v,x]` | 0.130265 ± 0.027630 | 0.129477 ± 0.011148 | 0.150667 ± 0.024474 |
| `J[v,v]` | 0.169826 ± 0.022103 | 0.224508 ± 0.042894 | 0.233649 ± 0.008350 |
| `J[v,t]` | 0.258387 ± 0.001127 | 0.256736 ± 0.005073 | 0.259031 ± 0.009772 |
| Final-row entries | 0 exactly | 0 exactly | 0 exactly |

The analytically nonzero forcing derivative also has R² `-0.022035 ± 0.008901`, `-0.009269 ± 0.039665`, and `-0.028100 ± 0.077748` for passive, `x/v`, and `x/v/t`, respectively. Corresponding learned/true amplitude ratios are `0.064527 ± 0.015635`, `0.157221 ± 0.093338`, and `0.230373 ± 0.106952`.

This plot shows analytical `J[v,t]` and the three learned seed ensembles over 768 phase-distributed clean evaluation states.

![True versus learned forcing derivative](outputs/linear_forced_oscillator/geometry/time_column_comparison.png)

This 3×3 plot shows every analytical augmented-Jacobian entry and the corresponding three learned seed ensembles on those same held-out phase states.

![All augmented Jacobian components](outputs/linear_forced_oscillator/geometry/all_components_comparison.png)

The learned curves remain nearly flat or non-sinusoidal. An isolated positive forcing R² for model seed 43 in each branched condition is not reproduced by the other seeds, so there is no clear ensemble improvement.

### Conclusion

The observed stopping-category pattern is **neither helps**. The diagnostic verifies progressively stronger and ultimately full local augmented-state coverage, but `x/v` branching does not improve the physical block and genuine `t` branching does not improve the time column or `J[v,t]`. The ensemble physical-block and full-Jacobian scores are modestly worse than passive, while trajectory prediction remains comparably strong. Under these perturbation scales, matched window budget, and unchanged default learning procedure, local directional excitation is probably not the primary explanation for the failure. No subsequent oscillator, encoding, noise/frequency sweep, architecture, regularizer, or objective was attempted.

</details>
<details>
<summary><strong>2026-08-24–2026-08-25 — Linear periodic oscillator with explicit known forcing input</strong></summary>

### Motivation

This diagnostic tests whether the previous failure to recover the nonautonomous forcing derivative is a physical-model failure or a parameterization failure. Instead of asking the model to infer periodic forcing through an unwrapped time coordinate, the exact bounded forcing input is included in the state. The state is `(x, v, u, q)`, with `u=0.3 cos(1.2t)` and `q=0.3 sin(1.2t)`, and the autonomous system is

```text
x' = v
v' = -x - 0.2v + u
u' = -1.2q
q' =  1.2u
```

The model learns the two physical Jacobian rows. The two forcing-generator rows are fixed analytically, so the experiment specifically tests whether the physical response to the supplied forcing can be recovered.

### Exact run specification

- Experiment configuration: [`linear_forced_explicit_forcing.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_explicit_forcing.yaml)
- Data configuration: [`linear_forced_quadrature_oscillator.yaml`](JacobianODE/jacobians/conf/data/linear_forced_quadrature_oscillator.yaml)
- Array launcher: [`run_linear_forced_explicit_forcing.sbatch`](scripts/slurm/run_linear_forced_explicit_forcing.sbatch)
- Collector: [`collect_linear_forced_explicit_forcing.py`](scripts/collect_linear_forced_explicit_forcing.py)
- Raw per-run metrics: [`metrics.csv`](outputs/linear_forced_oscillator/explicit_forcing/metrics.csv)
- Aggregate metrics: [`summary_metrics.csv`](outputs/linear_forced_oscillator/explicit_forcing/summary_metrics.csv)
- Validated run/checkpoint manifest: [`manifest.json`](outputs/linear_forced_oscillator/explicit_forcing/manifest.json)
- W&B project: [`JacobianODE-linear-forced-explicit-input`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-explicit-input)

All runs use `k=1.0`, `c=0.2`, forcing amplitude `0.3`, forcing frequency `1.2`, and base integration step `0.005`. Clean training data consist of 312 independent one-period resets with 100 sampled points per reset, uniformly sampled physical initial conditions, and uniformly distributed forcing phase/cycle. Observation and process noise are both zero. Training uses the existing MLP and direct trajectory-plus-loop-closure objective with loop weight `1e-4`; the seed-0 held-out result was already near exact, so no loop-weight tuning was performed. Evaluation uses the same eight independent clean seed-43, 12-period held-out trajectories for every model.

Rerun from the repository root with:

```bash
sbatch scripts/slurm/run_linear_forced_explicit_forcing.sbatch
python scripts/collect_linear_forced_explicit_forcing.py
```

The five SLURM tasks completed with exit code zero. Selected checkpoint epochs come from the mean-validation-loss checkpoint used by the collector.

| Run / model seed | SLURM task | W&B run | Selected checkpoint epoch | Final epoch |
|---|---|---|---:|---:|
| 0 / 42 | `21067106_0` | `xnk2qzit` | 6 | 8 |
| 1 / 43 | `21160333_1` | `9srrmgxq` | 7 | 12 |
| 2 / 44 | `21160333_2` | `82jzgzer` | 25 | 27 |
| 3 / 45 | `21163781_3` | `2yz4p8a3` | 14 | 16 |
| 4 / 46 | `21165495_4` | `bqfrfmx8` | 22 | 28 |

### Common clean held-out evaluation

Values are mean ± sample standard deviation over five model initializations. Jacobian metrics are recomputed from each exact selected checkpoint on the common clean held-out trajectories.

| Metric | Mean ± sample SD |
|---|---:|
| Learned forcing coefficient `J[v,u]` (truth `1.0`) | `0.999111 ± 0.000639` |
| `J[v,u]` RMSE | `0.002579 ± 0.001433` |
| Full forcing column NRMSE | `0.003358 ± 0.001655` |
| `J[v,x]` RMSE (truth `-1.0`) | `0.004251 ± 0.001769` |
| `J[v,v]` RMSE (truth `-0.2`) | `0.003822 ± 0.001823` |
| Physical block NRMSE / R² | `0.004877 ± 0.000668` / `0.999976 ± 0.000006` |
| Entire learned two-row block NRMSE / R² | `0.004819 ± 0.000772` / `0.999976 ± 0.000008` |
| Full 4×4 Jacobian NRMSE / R² | `0.003453 ± 0.000553` / `0.999988 ± 0.000004` |
| Fixed forcing-generator rows, maximum absolute error | `4.76837e-8 ± 0` |
| Physical one-step MSE | `7.55639e-10 ± 1.88173e-10` |
| Physical free-run MSE | `8.70570e-9 ± 5.91837e-9` |
| Physical trajectory R² | `0.999999964 ± 0.000000053` |

This plot shows all eight learned physical-row entries against their analytical values along one clean held-out trajectory. The orange line is the five-model mean and the shaded region is the five-model range.

![Learned physical Jacobian rows versus truth](outputs/linear_forced_oscillator/explicit_forcing/learned_physical_rows_ensemble.png)

This plot shows all 16 analytical and estimated augmented-Jacobian entries, including the two analytically fixed forcing-generator rows, on the same held-out trajectory.

![Full explicit-forcing Jacobian versus truth](outputs/linear_forced_oscillator/explicit_forcing/jacobian_entries_ensemble.png)

### Conclusion

Supplying the actual bounded forcing input makes the oscillator Jacobian recoverable across all five initializations. The physical response coefficient to forcing is centered within `0.000889` of its true value, the learned physical block has NRMSE below `0.005`, and clean free-run trajectories are essentially exact. This strongly localizes the earlier failure to the time/forcing parameterization and identifiability of the unwrapped-time representation, rather than to an inability of the model or objective to learn the linear oscillator's physical dynamics. The diagnostic does not establish that the forcing generator itself can be learned, because its two rows were supplied analytically by construction.

</details>

<details>
<summary><strong>2026-08-25 — Linear forced oscillator passive training-data scaling at 0% observation noise</strong></summary>

### Motivation

This controlled experiment tests whether the poor clean-data Jacobian recovery of the independent short-reset linear forced oscillator is simply a finite-training-data problem. It scales only the number of one-period training trajectories by `1×`, `2×`, `3×`, `5×`, and `10×`, with three model initializations per scale. All system, representation, trajectory geometry, validation and held-out data, model, optimizer, objective, and convergence settings are otherwise unchanged.

### Exact run specification

- Scaling configuration: [`linear_forced_training_data_scaling.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_training_data_scaling.yaml)
- Original `1×` configuration: [`linear_forced_short_resets.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_short_resets.yaml)
- Preflight: [`script`](scripts/preflight_linear_forced_training_data_scaling.py) and [`JSON`](outputs/linear_forced_oscillator/training_data_scaling/preflight.json)
- Slurm launchers: [`single-condition array`](scripts/slurm/run_linear_forced_training_data_scaling.sbatch), [`sequential seed lanes`](scripts/slurm/run_linear_forced_training_data_scaling_lane.sbatch), and [`worker`](scripts/slurm/run_linear_forced_training_data_scaling_worker.sh)
- Collector: [`collect_linear_forced_training_data_scaling.py`](scripts/collect_linear_forced_training_data_scaling.py)
- Raw per-run metrics: [`per_run_metrics.csv`](outputs/linear_forced_oscillator/training_data_scaling/per_run_metrics.csv)
- Aggregate table: [`summary_by_scale.csv`](outputs/linear_forced_oscillator/training_data_scaling/summary_by_scale.csv)
- Machine-readable summary: [`summary.json`](outputs/linear_forced_oscillator/training_data_scaling/summary.json)
- W&B project: [`JacobianODE-linear-forced-baseline`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline), group `linear-forced-training-data-scaling`

The analytical augmented-state system and Jacobian are

```text
x' = v
v' = -x - 0.2v + 0.3 cos(1.2t)
t' = 1

J(t) = [[ 0,    1,             0],
        [-1, -0.2, -0.36 sin(1.2t)],
        [ 0,    0,             0]]
```

The final augmented Jacobian row is fixed to zero by construction in every model. Training trajectories contain 100 points over one forcing period and use the same seed-42 independent uniform distributions over `x`, `v`, forcing phase, and unwrapped starting cycle as the original short-reset experiment. Deterministic independent random streams make the realized datasets exact prefixes: `1× ⊂ 2× ⊂ 3× ⊂ 5× ⊂ 10×`. Preflight verified that hierarchy and recorded distinct training-array SHA-256 hashes. The original seed-42 validation set and independent clean seed-43 held-out set were not regenerated or merged with training.

The inherited integer limit of 500 train batches per epoch would have hidden most additional data. It was replaced only for this sweep by the equivalent fractional limit `0.342`, preserving approximately 34.2% exposure per epoch at every scale: 500, 1,000, 1,500, 2,501, and 5,001 batches. Batch size `16`, gradient accumulation `4`, and the existing percent-threshold early-stopping rule remain unchanged. Consequently, optimizer steps and examples seen vary with both scale and convergence, and are recorded rather than assumed.

Rerun from the repository root with:

```bash
.venv/bin/python scripts/preflight_linear_forced_training_data_scaling.py
sbatch --array=0-14%2 scripts/slurm/run_linear_forced_training_data_scaling.sbatch
.venv/bin/python scripts/collect_linear_forced_training_data_scaling.py
```

The actual cluster execution used `ou_bcs_normal` and packed the post-`1×` conditions into three sequential seed lanes:

```bash
sbatch --array=0-1%2 scripts/slurm/run_linear_forced_training_data_scaling.sbatch  # 21167252
sbatch --array=2 scripts/slurm/run_linear_forced_training_data_scaling.sbatch      # 21167488
sbatch --array=0-1%2 scripts/slurm/run_linear_forced_training_data_scaling_lane.sbatch  # 21168197
sbatch --array=2 scripts/slurm/run_linear_forced_training_data_scaling_lane.sbatch      # 21168536
```

Every Slurm task completed with exit code zero. The resolved configurations all specify the identical held-out contract `(seed=43, trajectories=8, observation noise=0, spacing=10)`. All 15 clean held-out diagnostic images are byte-identical (SHA-256 `7cb4e1f7d771c587419281432f12d533b394aaf46130669c33b8a1957df9c4f1`).

### Data and actual training exposure

Seed-indexed lists below are ordered model seeds `42`, `43`, `44`. Raw points and available windows are exact dataset sizes; optimizer steps and examples seen are the actual completed-run counters.

| Scale | Trajectories | Raw points | Available windows | Batches/epoch | Epochs by seed | Optimizer steps by seed | Examples seen by seed |
|---:|---:|---:|---:|---:|---|---|---|
| `1×` | 312 | 31,200 | 23,400 | 500 | `[6, 26, 4]` | `[750, 3250, 500]` | `[48000, 208000, 32000]` |
| `2×` | 624 | 62,400 | 46,800 | 1,000 | `[4, 4, 3]` | `[1000, 1000, 750]` | `[64000, 64000, 48000]` |
| `3×` | 936 | 93,600 | 70,200 | 1,500 | `[3, 14, 4]` | `[1125, 5250, 1500]` | `[72000, 336000, 96000]` |
| `5×` | 1,560 | 156,000 | 117,000 | 2,501 | `[5, 18, 6]` | `[3130, 11268, 3756]` | `[200080, 720288, 240096]` |
| `10×` | 3,120 | 312,000 | 234,000 | 5,001 | `[24, 16, 14]` | `[30024, 20016, 17514]` | `[1920384, 1280256, 1120224]` |

The `10×` models therefore saw 1.12–1.92 million training examples and 17,514–30,024 optimizer steps. The largest dataset was not silently reduced to the original 500-batch budget.

### Common clean held-out evaluation

Values are mean ± sample standard deviation over three model initializations. RMSE is reported in direct analytical-Jacobian units.

| Scale | Trajectory MSE / R² | Full augmented Jacobian RMSE / R² | Physical 2×2 block RMSE / R² | Time/forcing column RMSE / R² |
|---:|---:|---:|---:|---:|
| `1×` | `4.39328e-4 ± 1.34e-5` / `0.992154 ± 0.001323` | `0.120336 ± 0.005387` / `0.937882 ± 0.005620` | `0.127687 ± 0.009339` / `0.967759 ± 0.004800` | `0.180319 ± 0.003998` / `0.004196 ± 0.043900` |
| `2×` | `5.72901e-4 ± 1.39e-4` / `0.989682 ± 0.002406` | `0.122510 ± 0.006172` / `0.935594 ± 0.006540` | `0.130151 ± 0.014948` / `0.966329 ± 0.007740` | `0.182944 ± 0.003477` / `-0.024920 ± 0.039200` |
| `3×` | `4.50552e-4 ± 1.09e-4` / `0.992238 ± 0.001568` | `0.123343 ± 0.014602` / `0.934217 ± 0.014900` | `0.133435 ± 0.026938` / `0.963963 ± 0.013400` | `0.180274 ± 0.006027` / `0.004274 ± 0.065900` |
| `5×` | `4.95570e-4 ± 6.36e-5` / `0.991413 ± 0.001708` | `0.111199 ± 0.006404` / `0.946910 ± 0.006030` | `0.109137 ± 0.010658` / `0.976381 ± 0.004510` | `0.178258 ± 0.005155` / `0.026612 ± 0.055800` |
| `10×` | `4.40522e-4 ± 1.05e-5` / `0.992987 ± 0.000179` | `0.102677 ± 0.000273` / `0.954835 ± 0.000240` | `0.093074 ± 0.000680` / `0.982930 ± 0.000249` | `0.173538 ± 0.000076` / `0.077981 ± 0.000807` |

The final fixed row has maximum absolute error exactly `0` in every model.

Individual learned-entry RMSE values are:

| Analytical entry | `1×` | `2×` | `3×` | `5×` | `10×` |
|---|---:|---:|---:|---:|---:|
| `∂ẋ/∂x = 0` | `0.007805 ± 0.002870` | `0.015908 ± 0.019800` | `0.007217 ± 0.007480` | `0.004584 ± 0.002240` | `0.004350 ± 0.002010` |
| `∂ẋ/∂v = 1` | `0.067810 ± 0.016900` | `0.072257 ± 0.009680` | `0.060362 ± 0.012000` | `0.050190 ± 0.005500` | `0.031445 ± 0.007590` |
| `∂ẋ/∂t = 0` | `0.010971 ± 0.004060` | `0.007302 ± 0.003580` | `0.006880 ± 0.002020` | `0.006315 ± 0.003270` | `0.002749 ± 0.000649` |
| `∂v̇/∂x = -1` | `0.143806 ± 0.016700` | `0.118790 ± 0.025000` | `0.141409 ± 0.046900` | `0.106519 ± 0.001780` | `0.100109 ± 0.005670` |
| `∂v̇/∂v = -0.2` | `0.198109 ± 0.026800` | `0.218174 ± 0.025300` | `0.215769 ± 0.044300` | `0.183295 ± 0.025600` | `0.153454 ± 0.004340` |
| `∂v̇/∂t = -0.36 sin(1.2t)` | `0.254753 ± 0.005560` | `0.258604 ± 0.004810` | `0.254849 ± 0.008510` | `0.252002 ± 0.007250` | `0.245404 ± 0.000100` |
| `∂v̇/∂t` R² | `0.006202 ± 0.043200` | `-0.023977 ± 0.038300` | `0.005036 ± 0.065800` | `0.027327 ± 0.055400` | `0.078097 ± 0.000755` |

Per-entry R² is mathematically undefined for the other five entries because each analytical target is constant over all held-out samples; their direct RMSE is the meaningful entry-wise statistic. Aggregate physical-block and time-column R² remain defined because their analytical targets vary across entries or time.

This figure shows individual seeds and mean ± sample standard deviation for the physical Jacobian block, time/forcing column, trajectory MSE, and all six learned Jacobian-entry RMSEs.

![Passive short-trajectory training-data scaling summary](outputs/linear_forced_oscillator/training_data_scaling/summary.png)

These component panels show the analytic Jacobian and all three learned model seeds, binned over the common clean held-out states by forcing phase, for the `1×` dataset.

![Component-wise Jacobian recovery at 1x data](outputs/linear_forced_oscillator/training_data_scaling/components_1x.png)

These component panels show the same analytic comparison and held-out states for the `3×` dataset, using the same component-wise axis limits as the other scales.

![Component-wise Jacobian recovery at 3x data](outputs/linear_forced_oscillator/training_data_scaling/components_3x.png)

These component panels show the same analytic comparison and held-out states for the `10×` dataset, using the same component-wise axis limits as the other scales.

![Component-wise Jacobian recovery at 10x data](outputs/linear_forced_oscillator/training_data_scaling/components_10x.png)

This comparison overlays the three-seed mean ± sample standard deviation for `1×`, `3×`, and `10×` against the analytic value in each learned Jacobian component.

![Component-wise comparison across 1x, 3x, and 10x data](outputs/linear_forced_oscillator/training_data_scaling/components_comparison_1x_3x_10x.png)

### Interpretation

The result is mixed rather than a clear monotonic recovery. From `1×` through `3×`, physical-block and full-Jacobian errors are flat or slightly worse. They improve at `5×` and `10×`: the `10×` physical-block RMSE is 27.1% below `1×`, and full-Jacobian RMSE is 14.7% lower. Several constant physical derivatives benefit, especially `∂ẋ/∂v`, but `∂v̇/∂x` still has RMSE `0.1001` against magnitude `1`, and `∂v̇/∂v` has RMSE `0.1535` against magnitude `0.2`.

The scientifically central forcing derivative does not recover. The time-column RMSE falls only 3.8% from `0.180319` to `0.173538`; `∂v̇/∂t` RMSE falls only 3.7% from `0.254753` to `0.245404`, and its R² reaches only `0.0781`, leaving about 92% of its held-out variation unexplained. Trajectory reconstruction remains uniformly strong but does not improve systematically (`R² ≈ 0.99` at every scale).

Increasing passive short-trajectory data volume therefore helps the physical state block at sufficiently large scale, but it does **not** plausibly explain the main 0%-noise time/forcing-column failure. Even after exact `10×` nested scaling, more than one million examples seen per model, and tens of thousands of optimizer steps, the forcing derivative remains essentially unidentified. This is best classified as **physical-block improvement at high data volume, with saturation/no meaningful recovery of the time/forcing column despite good trajectories**. No subsequent experiment was started.

### W&B runs

| Scale | Model seeds 42, 43, 44 |
|---:|---|
| `1×` | [`opubwl7j`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/opubwl7j), [`xyj34ong`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/xyj34ong), [`za1gpoye`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/za1gpoye) |
| `2×` | [`yip7n5gn`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/yip7n5gn), [`ato57o5j`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/ato57o5j), [`ckb06c3g`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/ckb06c3g) |
| `3×` | [`eeatgc8n`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/eeatgc8n), [`r2817qyj`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/r2817qyj), [`djvat378`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/djvat378) |
| `5×` | [`2ljgdqkx`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/2ljgdqkx), [`eazfrtuz`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/eazfrtuz), [`aaiovwb5`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/aaiovwb5) |
| `10×` | [`6bgcavyj`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/6bgcavyj), [`uhrspb7t`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/uhrspb7t), [`8fyk47il`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/8fyk47il) |

</details>

<details>
<summary><strong>2026-08-25 — Fixed-budget x/v/t-branched linear forced oscillator</strong></summary>

### Motivation

The matched `x/v/t` seed-43 run selected epoch 21 by trajectory validation loss but continued improving its validation forcing derivative through epoch 31, when percent-threshold early stopping ended training. This follow-up repeats that raw-time augmented-state condition and model initialization with a fixed 50,000-batch budget, disables early stopping, and selects the final model directly by validation `J[v,t]` RMSE. The purpose is to test whether the prior stopping and selection criterion prevented later forcing recovery; the explicit-known-forcing parameterization is not used.

### Exact run specification

- Tracked config: [`JacobianODE/jacobians/conf/experiment/linear_forced_geometry_xvt_fixed_budget.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_geometry_xvt_fixed_budget.yaml)
- Launcher: [`scripts/slurm/run_linear_forced_xvt_fixed_budget.sbatch`](scripts/slurm/run_linear_forced_xvt_fixed_budget.sbatch)
- Resolved config and overrides: [`config.yaml`](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/hydra/.hydra/config.yaml), [`overrides.yaml`](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/hydra/.hydra/overrides.yaml)
- Raw held-out results: [`results.json`](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/results.json)
- W&B run: [`85tmdxj3`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/85tmdxj3)
- SLURM job `21167112`: `COMPLETED` on `ou_bcs_normal` in `02:31:43`, exit code `0`

The system, seed-42 development data, clean seed-43 held-out trajectories, matched `x/v/t` branching geometry, architecture, optimizer and scheduler, direct and loop-closure objectives, and model initialization seed `43` are unchanged from `linear_forced_geometry_xvt` run number `1`.

| Training factor | Exact value |
|---|---:|
| Early stopping | disabled |
| Epochs completed | 100 |
| Training batches per epoch | 500 |
| Total batches / examples | 50,000 / 800,000 |
| Gradient accumulation | 4 |
| Optimizer steps | 12,500 |
| Primary checkpoint monitor | validation `J[v,t]` RMSE, minimum |
| Selected primary checkpoint | `epoch=98-step=12375.ckpt` |
| Independent trajectory-best checkpoint | epoch 98, same selected state |

Rerun from the repository root with:

```bash
sbatch --partition=ou_bcs_normal scripts/slurm/run_linear_forced_xvt_fixed_budget.sbatch
```

### Training history

| Logged validation metric | Epoch 21 | Epoch 31 | Selected epoch 98 | Final epoch 99 |
|---|---:|---:|---:|---:|
| `J[v,t]` RMSE | 0.203138 | 0.191546 | **0.169844** | 0.171039 |
| `J[v,t]` correlation | 0.131273 | 0.215853 | **0.396568** | 0.387627 |
| `J[v,t]` amplitude ratio | 0.462447 | 0.540558 | 0.606619 | **0.609608** |
| Full Jacobian RMSE | 0.107773 | 0.097187 | 0.099471 | 0.098818 |
| Physical-block RMSE | 0.122501 | 0.105509 | 0.117640 | 0.115805 |
| Mean trajectory validation loss | 9.89668e-5 | 1.19301e-4 | **7.86195e-5** | 8.76246e-5 |

Validation forcing recovery continued well beyond the previous stopping epoch and reached its best RMSE at epoch 98. Full-Jacobian validation RMSE reached its separate minimum `0.0947945` at epoch 41, while physical-block validation RMSE reached `0.100675` at epoch 24; selecting specifically for forcing therefore does not select either of those component-wise minima.

### Common clean held-out evaluation

| Metric | Earlier epoch-21 checkpoint | Fixed-budget epoch-98 checkpoint |
|---|---:|---:|
| Physical free-run MSE / R² | 3.77490e-4 / 0.995017 | 4.95684e-4 / 0.993109 |
| Full Jacobian RMSE / R² | 0.127510 / 0.930347 | **0.115186 / 0.943161** |
| Physical-block RMSE / R² | 0.144726 / 0.958728 | **0.121690 / 0.970821** |
| Time-column RMSE / R² | 0.176844 / 0.042526 | **0.173459 / 0.078822** |
| `J[v,t]` RMSE / R² | 0.249866 / 0.044269 | **0.245263 / 0.079158** |
| `J[v,t]` correlation / amplitude ratio | 0.230459 / 0.322963 | **0.297475 / 0.387346** |
| Final-row maximum absolute value | 0 exactly | 0 exactly |

Relative to the earlier epoch-21 checkpoint, forcing-entry RMSE decreases by 1.84%, forcing correlation rises by `0.0670`, and amplitude ratio rises by 19.9%. Full- and physical-block Jacobian RMSE decrease by 9.67% and 15.9%, respectively. Physical trajectory free-run MSE increases by 31.3%, although physical trajectory R² remains `0.993109`.

### Plots

This plot shows the clean seed-43 held-out trajectories used for the fixed-budget evaluation.

![Fixed-budget x/v/t held-out trajectories](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/diagnostics/clean_heldout.png)

This plot compares the analytical and epoch-98 learned time-column entries along a held-out trajectory and across all held-out samples by forcing phase.

![Fixed-budget x/v/t time-column Jacobian](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/diagnostics/clean_heldout_time_jacobian.png)

This grid compares all nine analytical and epoch-98 learned augmented-Jacobian entries along clean held-out trajectory 0; each panel reports RMSE on that supplied trajectory.

![Fixed-budget x/v/t Jacobian components](outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_1/diagnostics/jacobian_entries/clean_heldout.png)

### Interpretation

The result confirms that the earlier stopping rule was premature for the forcing-learning objective: the same seed and data geometry continued improving validation `J[v,t]` for dozens of epochs, and the forcing-selected checkpoint improved every aggregate held-out Jacobian measure relative to the earlier epoch-21 checkpoint. The benefit is nevertheless modest on the central held-out forcing derivative. Its R² increases only to `0.0792`, correlation to `0.2975`, and amplitude ratio to `0.3873`; most held-out forcing-derivative variation remains unexplained. Fixed-budget training is therefore better than the prior early-stopped run, but does not by itself resolve forcing identifiability. No run beyond 100 epochs or additional fixed-budget model seed was attempted.

</details>

<details>
<summary><strong>2026-08-25 — Twelve-period x/v/t-branched linear forced oscillator</strong></summary>

### Motivation

This follow-up tests whether the one-period duration of the matched raw-time `x/v/t` training branches limited Jacobian recovery. It changes every training branch from one forcing period to 12 periods with 100 points per period, matching the development-validation and independent held-out trajectory duration and sampled interval. The oscillator, raw augmented state `(x,v,t)`, 60-anchor seven-branch geometry, perturbation sizes, seed-42 data identities, seed-43 model initialization and held-out data, zero-noise contract, MLP, direct and loop-closure objectives, and fixed 50,000-batch budget are otherwise inherited from the completed fixed-budget experiment.

The existing anchor sampler draws the initial cycle from `[0,11)` and forcing phase uniformly over `[0,2π)`. Retaining that design with 12-period branches extends raw unwrapped training time to nearly 23 periods, beyond the evaluation trajectories' `0–12`-period support. Restricting starts to the first cycle would remove the intended across-cycle sampling, so the existing time sampler was preserved and this raw-time support extension is an explicit limitation of the comparison.

### Exact run specification

- Tracked config: [`linear_forced_geometry_xvt_long_trajectories_fixed_budget.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_geometry_xvt_long_trajectories_fixed_budget.yaml)
- Launcher: [`run_linear_forced_xvt_long_trajectories_fixed_budget.sbatch`](scripts/slurm/run_linear_forced_xvt_long_trajectories_fixed_budget.sbatch)
- Resolved config and overrides: [`config.yaml`](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/hydra/.hydra/config.yaml), [`overrides.yaml`](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/hydra/.hydra/overrides.yaml)
- Raw held-out results: [`results.json`](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/results.json)
- W&B run: [`sh6hid3o`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-baseline/runs/sh6hid3o), group `linear-forced-xvt-long-12period-fixed-budget`
- SLURM job `21234081`: `COMPLETED` on `ou_bcs_high` in `01:31:10`, exit code `0`

| Training factor | Exact value |
|---|---:|
| Training construction | 60 anchors × 7 matched branches |
| Branch duration / sampling | 12 periods / 100 points per period |
| Raw training trajectories / points | 420 / 504,000 |
| Available / deterministically selected windows | 493,500 / 22,500 |
| Available / used batches per epoch | 1,407 / 500 |
| Epochs / total batches / examples | 100 / 50,000 / 800,000 |
| Gradient accumulation / optimizer steps | 4 / 12,500 |
| Observation / process / training-input noise | 0 / 0 / 0 |
| Primary validation checkpoint | epoch 97, `J[v,t]` RMSE `0.24005878` |
| Independent trajectory-best checkpoint | epoch 25, trajectory loss `0.0002399552` |

The two saved checkpoints are [`epoch=97-step=12250.ckpt`](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/artifacts/JacobianODE-linear-forced-baseline/sh6hid3o/checkpoints/epoch=97-step=12250.ckpt) and [`trajectory-best-epoch=25-step=3250.ckpt`](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/artifacts/JacobianODE-linear-forced-baseline/sh6hid3o/checkpoints/trajectory-best-epoch=25-step=3250.ckpt). Held-out metrics below use the primary forcing-selected epoch-97 checkpoint; the trajectory-selected checkpoint was saved but was not separately evaluated on held-out data.

Rerun from the repository root with:

```bash
sbatch scripts/slurm/run_linear_forced_xvt_long_trajectories_fixed_budget.sbatch
```

### Common clean held-out evaluation

| Metric | One-period fixed-budget | Twelve-period fixed-budget |
|---|---:|---:|
| Physical free-run MSE / R² | `4.95684e-4` / `0.993109` | **`1.28502e-4` / `0.996962`** |
| Full Jacobian RMSE / R² | **`0.115186` / `0.943161`** | `0.150731` / `0.902669` |
| Physical-block RMSE / R² | **`0.121690` / `0.970821`** | `0.187438` / `0.930773` |
| Time-column RMSE / R² | **`0.173459` / `0.078822`** | `0.178810` / `0.021117` |
| `J[v,t]` RMSE / R² | **`0.245263` / `0.079158`** | `0.252851` / `0.021299` |
| `J[v,t]` correlation / amplitude ratio | **`0.297475` / `0.387346`** | `0.219704` / `0.059193` |
| Final-row maximum absolute value | 0 exactly | 0 exactly |

Relative to the matched one-period fixed-budget run, 12-period training reduces physical free-run MSE by 74.1% and raises physical trajectory R² by `0.00385`. It simultaneously increases full-Jacobian RMSE by 30.9%, physical-block RMSE by 54.0%, and forcing-entry RMSE by 3.09%. Forcing correlation falls by `0.0778`, and the learned/true forcing-derivative amplitude ratio falls by 84.7% from `0.3873` to `0.0592`.

### Plots

This plot shows the unchanged clean seed-43 held-out trajectories used for evaluation.

![Twelve-period x/v/t held-out trajectories](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/diagnostics/clean_heldout.png)

This plot compares analytical and epoch-97 learned time-column entries along a held-out trajectory and across all held-out samples by forcing phase.

![Twelve-period x/v/t time-column Jacobian](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/diagnostics/clean_heldout_time_jacobian.png)

This grid compares all nine analytical and epoch-97 learned augmented-Jacobian entries along clean held-out trajectory 0.

![Twelve-period x/v/t Jacobian components](outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_1/diagnostics/jacobian_entries/clean_heldout.png)

### Interpretation

Matching the long evaluation duration substantially improves trajectory prediction but does not recover the raw-time Jacobian. The learned forcing derivative remains small and largely unexplained on held-out data (`R²=0.0213`, amplitude ratio `0.0592`), while the physical Jacobian block is materially worse than in the one-period fixed-budget control. The result therefore separates trajectory accuracy from local derivative recovery even more sharply.

Because the preserved random initial cycles cause much of the 12-period training data to lie beyond the held-out raw-`t` range, this run does not isolate duration from raw-time support. It establishes that the requested long-branch design does not improve forcing recovery, but it does not establish that 12-period branches restricted to the evaluation time domain would behave the same way. No additional time-sampling scheme, duration, model seed, noise condition, or objective was run.

</details>

<details>
<summary><strong>2026-08-25 — Linear forced oscillator with exact sine/cosine phase augmentation</strong></summary>

### Motivation

This tightly controlled identifiability experiment replaces only the raw augmented-time coordinate with the known circular phase `(c,s)=(cos(ωt),sin(ωt))`. It tests whether supplying the periodic structure makes the external-input contribution identifiable while preserving the autonomous physical Jacobian. No harmonics, new waveform, regularizer, rank constraint, variability penalty, noise condition, or higher-dimensional system was added.

### Exact run specification

- Phase system implementation and metadata: [`flows.py`](JacobianODE/dysts_sim/flows.py) and [`linear_forced_phase_oscillator.json`](JacobianODE/dysts_sim/data/linear_forced_phase_oscillator.json)
- Data and experiment configurations: [`linear_forced_phase_oscillator.yaml`](JacobianODE/jacobians/conf/data/linear_forced_phase_oscillator.yaml), [`linear_forced_phase.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_phase.yaml), and matched [`linear_forced_phase_raw_time_control.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_phase_raw_time_control.yaml)
- Preflight: [`script`](scripts/preflight_linear_forced_phase.py) and [`JSON`](outputs/linear_forced_oscillator/phase/preflight/preflight.json)
- End-to-end smoke runner and result: [`run_linear_forced_phase_sanity.py`](scripts/run_linear_forced_phase_sanity.py) and [`results.json`](outputs/linear_forced_oscillator/phase/sanity_complete/results.json)
- Cluster launchers: [`sequential lane`](scripts/slurm/run_linear_forced_phase_lane.sbatch), [`phase single-seed`](scripts/slurm/run_linear_forced_phase.sbatch), and [`raw-time single-seed`](scripts/slurm/run_linear_forced_phase_raw_time_control.sbatch)
- Collector: [`collect_linear_forced_phase.py`](scripts/collect_linear_forced_phase.py)
- Machine-readable results: [`summary.json`](outputs/linear_forced_oscillator/phase/summary.json), [`comparison.csv`](outputs/linear_forced_oscillator/phase/comparison.csv), [`phase_per_run_metrics.csv`](outputs/linear_forced_oscillator/phase/phase_per_run_metrics.csv), [`raw_time_per_run_metrics.csv`](outputs/linear_forced_oscillator/phase/raw_time_per_run_metrics.csv), and [`phase_entry_metrics.csv`](outputs/linear_forced_oscillator/phase/phase_entry_metrics.csv)
- Representative resolved configurations: phase [`config.yaml`](outputs/linear_forced_oscillator/phase/seed_0/hydra/.hydra/config.yaml) / [`overrides.yaml`](outputs/linear_forced_oscillator/phase/seed_0/hydra/.hydra/overrides.yaml), and raw-time [`config.yaml`](outputs/linear_forced_oscillator/phase/raw_time/seed_0/hydra/.hydra/config.yaml) / [`overrides.yaml`](outputs/linear_forced_oscillator/phase/raw_time/seed_0/hydra/.hydra/overrides.yaml)
- W&B project: [`JacobianODE-linear-forced-phase`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase)

The phase condition is

```text
x' = v
v' = -x - 0.2v + 0.3c
c' = -1.2s
s' =  1.2c

J = [[ 0,    1,   0,    0],
     [-1, -0.2, 0.3,    0],
     [ 0,    0,   0, -1.2],
     [ 0,    0, 1.2,    0]]
```

Raw time is never returned as a model coordinate in this condition. The physical trajectory is generated by the existing `LinearForcedOscillator`, after which `c` and `s` are computed exactly from its sampled augmented time with the same `ω=1.2`. Observation noise is `0` and its configured application indices remain physical state only `[x,v]`; process noise is also `0`. The bottom two rows are immutable model buffers, so the final network layer emits only the eight entries in the first two rows.

All nonrepresentation factors match the latest independent-short-reset raw-time baseline: `A=0.3`, damping `0.2`, `ω=1.2`, seed-42 data, 312 one-period training trajectories with 100 points and sampled `dt=0.052403547182481955`, uniform `x,v∈[-1,1]`, uniform initial phase `[0,2π)`, configured initial cycles `[0,11)`, 25-point windows, the original seed-42 26/6 development split and seed-43 eight-trajectory clean held-out evaluation, hidden widths `[256,1024,2048,2048]`, SiLU, AdamW (`lr=1e-4`, weight decay `1e-4`), batch size 16, gradient accumulation 4, direct trajectory loss, loop-closure weight `1e-4`, 500 train and 100 validation batches per epoch, validation trajectory-loss checkpointing, and percent-threshold early stopping. Run numbers `0`–`4` use model seeds `42`–`46`.

The preflight regenerated both parameterizations and verified: physical training arrays were bit-identical; the phase transform had maximum difference `0`; `max|c²+s²-1|=2.220446049250313e-16`; the analytic Jacobian differed from the requested matrix by `0`; the phase rows differed from their immutable buffer by `0`; the buffer had zero learned parameters; and every matched configuration contract passed. The one-epoch smoke job ran direct and loop-closure training, validation, checkpoint recovery, held-out evaluation, and diagnostics end-to-end with two batches per stage.

Rerun from the repository root with:

```bash
.venv/bin/python scripts/preflight_linear_forced_phase.py
.venv/bin/python scripts/run_linear_forced_phase_sanity.py +experiment=linear_forced_phase \
  training.trainer_params.max_epochs=1 training.trainer_params.limit_train_batches=2 \
  training.trainer_params.limit_val_batches=2 training.trainer_params.limit_test_batches=2 \
  training.trainer_params.num_sanity_val_steps=0 training.early_stopping=null \
  training.model_checkpoint.save_top_k=1
sbatch scripts/slurm/run_linear_forced_phase_lane.sbatch phase
sbatch scripts/slurm/run_linear_forced_phase_lane.sbatch raw_time
.venv/bin/python scripts/collect_linear_forced_phase.py
```

The two substantive lanes ran on `ou_bcs_normal`: phase job `21234817` completed in `01:14:30`, and raw-time job `21234818` completed in `00:54:30`; both had exit code `0`. Two earlier `ou_bcs_high` submissions, `21234742` and `21234753`, never started and were canceled before the normal-partition lanes were launched.

| Run / model seed | Phase W&B run | Phase selected / final epoch | Raw-time W&B run | Raw selected / final epoch |
|---|---|---:|---|---:|
| 0 / 42 | [`p0fkip8y`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/p0fkip8y) | 12 / 14 | [`hni0znqp`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/hni0znqp) | 4 / 6 |
| 1 / 43 | [`huoh09if`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/huoh09if) | 7 / 9 | [`om5f3cyf`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/om5f3cyf) | 1 / 3 |
| 2 / 44 | [`gyp50bmv`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/gyp50bmv) | 15 / 17 | [`koz81q77`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/koz81q77) | 3 / 5 |
| 3 / 45 | [`lulfg9x9`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/lulfg9x9) | 10 / 12 | [`5thdihg1`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/5thdihg1) | 2 / 11 |
| 4 / 46 | [`aokk8x9z`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/aokk8x9z) | 11 / 13 | [`otb3anez`](https://wandb.ai/phess2-massac/JacobianODE-linear-forced-phase/runs/otb3anez) | 3 / 5 |

### Common clean held-out evaluation

Values are mean ± sample standard deviation over five model initializations, recomputed from each exact validation-selected checkpoint. Direct learned-row RMSE compares a 2×3 raw-time row block with a 2×4 phase row block; R² and normalized external-entry error provide scale-aware comparisons. The independently cached held-out physical arrays differ by at most `4.08673e-13`, while fresh paired generation is bit-identical. Held-out `max|c²+s²-1|` is `2.22045e-16`.

| Metric | Raw time `(x,v,t)` | Exact phase `(x,v,c,s)` |
|---|---:|---:|
| Physical free-run trajectory MSE | `6.32337e-4 ± 1.77759e-4` | `9.66506e-9 ± 2.13378e-9` |
| Physical trajectory R² | `0.988711 ± 0.002946` | `0.999999940 ± 0` |
| Entire learned-row RMSE | `0.147676 ± 0.017818` | `0.006033 ± 0.000862` |
| Entire learned-row R² | `0.936907 ± 0.015986` | `0.999861 ± 0.000041` |
| Physical 2×2 block RMSE | `0.125107 ± 0.028920` | `0.007329 ± 0.000632` |
| Physical 2×2 block R² | `0.967841 ± 0.015827` | `0.999894 ± 0.000018` |
| External-entry NRMSE | `1.017396 ± 0.011657` for `J[v,t]` | `0.014536 ± 0.009342` for `J[v,c]` |

For raw time, `J[v,t]` RMSE is `0.258879 ± 0.002966`, R² is `-0.035203 ± 0.023857`, correlation is `0.031302 ± 0.053458`, and amplitude ratio is `0.124790 ± 0.053477`. For exact phase, pooled over all clean test points and seeds, `J[v,c]=0.3000075 ± 0.0050299` against target `A=0.3`. Its pooled bias is `7.51e-6` (`0.00250%` of `A`) and pooled RMSE is `0.0050299` (`1.6766%` of `A`); the mean seed-wise RMSE is `0.0043608 ± 0.0028025`. The spurious quadrature entry is `J[v,s]=-0.0017279 ± 0.0047280`, with pooled mean absolute magnitude `0.0038905` and RMS `0.0050339`; its mean seed-wise RMS is `0.0046279 ± 0.0022142`.

Phase learned-entry estimates pool all clean held-out points and all five seeds; entry RMSE values are mean ± sample SD across seeds.

| Learned entry | Target | Pooled estimate mean ± SD | RMSE across seeds |
|---|---:|---:|---:|
| `∂ẋ/∂x` | `0` | `-0.001311 ± 0.003171` | `0.003387 ± 0.000614` |
| `∂ẋ/∂v` | `1` | `0.991323 ± 0.003393` | `0.009228 ± 0.001437` |
| `∂ẋ/∂c` | `0` | `0.000641 ± 0.003247` | `0.003237 ± 0.000767` |
| `∂ẋ/∂s` | `0` | `0.002831 ± 0.003195` | `0.004258 ± 0.000334` |
| `∂v̇/∂x` | `-1` | `-0.991830 ± 0.005081` | `0.009610 ± 0.000523` |
| `∂v̇/∂v` | `-0.2` | `-0.198195 ± 0.004661` | `0.004686 ± 0.001943` |
| `∂v̇/∂c` | `0.3` | `0.300008 ± 0.005030` | `0.004361 ± 0.002802` |
| `∂v̇/∂s` | `0` | `-0.001728 ± 0.004728` | `0.004628 ± 0.002214` |

The two phase-generator rows have zero structural deviation from their immutable model buffer in every seed. Comparing the float32 buffer directly with the float64 analytic matrix gives only the expected maximum representation offset `4.76837e-8`; it is constant and unlearned.

### Plots

This plot shows all eight learned first-two-row entries over one clean held-out trajectory; the black analytical entries are constant, while the learned mean and five-seed range reveal any invented phase dependence.

![Exact-phase learned Jacobian rows over time](outputs/linear_forced_oscillator/phase/learned_phase_rows_ensemble.png)

This plot shows all 16 analytical and estimated phase-augmented Jacobian entries, including the two fixed generator rows, on one shared y-axis.

![Full exact-phase Jacobian over time](outputs/linear_forced_oscillator/phase/phase_jacobian_entries_ensemble.png)

This plot directly contrasts the failed raw-time `J[v,t]` recovery with the phase-condition `J[v,c]` and spurious `J[v,s]` entries on the same held-out trajectory geometry.

![Raw-time versus circular-phase external-input recovery](outputs/linear_forced_oscillator/phase/external_input_comparison.png)

### Interpretation

Yes: replacing raw time with the known unit-circle phase makes the external-input contribution substantially identifiable. External-entry NRMSE decreases by 98.6%, from approximately one full signal RMS to `0.0145`, and the recovered `J[v,c]` is centered within `7.51e-6` of `A=0.3`. The unused quadrature derivative remains small, although the time plots show residual phase-dependent ripple of a few `10^-3` in all learned constant entries rather than perfectly constant estimates.

Recovery of the autonomous physical dynamics is preserved and materially improved: physical-block RMSE decreases by 94.1% and its R² rises from `0.9678` to `0.99989`. Trajectory accuracy also becomes essentially exact. Because data, physical trajectories, optimizer, architecture apart from the required input/output dimensions, losses, loop closure, validation selection, held-out procedure, and seeds were matched, this result isolates the representation change. It supports the conclusion that the raw-time failure was primarily a periodic-input parameterization/identifiability problem, not a failure to learn the oscillator's autonomous physical dynamics. No weaker periodic prior or higher-dimensional follow-up was launched.

</details>

<details>
<summary><strong>2026-08-25 — Fourier-forced linear oscillator: raw time versus known periodic phase</strong></summary>

### Motivation

This controlled experiment weakens the preceding exact-sinusoid prior from “the input itself is a sinusoid” to “the input is an unknown smooth function of a known repeating phase.” The physical trajectories, data volume and short-reset geometry, architecture, optimizer and scheduler, direct trajectory-plus-loop-closure objective, validation and held-out splits, and five model seeds are matched between a raw-time `(x,v,t)` control and a periodic-phase `(x,v,c,s)` condition. Only the representation and the exactly fixed generator rows differ.

### Exact forcing and configuration

- Periodic-phase config: [`linear_forced_fourier_phase.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_fourier_phase.yaml)
- Matched raw-time config: [`linear_forced_fourier_raw_time.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_fourier_raw_time.yaml)
- Sanity config: [`linear_forced_fourier_phase_sanity.yaml`](JacobianODE/jacobians/conf/experiment/linear_forced_fourier_phase_sanity.yaml)
- Data configs: [`periodic phase`](JacobianODE/jacobians/conf/data/linear_forced_fourier_phase_oscillator.yaml) and [`raw time`](JacobianODE/jacobians/conf/data/linear_forced_fourier_oscillator.yaml)
- Preflight: [`script`](scripts/preflight_linear_forced_fourier_phase.py) and [`JSON`](outputs/linear_forced_oscillator/fourier_phase/preflight/preflight.json)
- Collector: [`collect_linear_forced_fourier_phase.py`](scripts/collect_linear_forced_fourier_phase.py)
- Raw per-run table: [`multiseed_metrics.csv`](outputs/linear_forced_oscillator/fourier_phase/multiseed_metrics.csv)
- Machine-readable comparison: [`comparison.json`](outputs/linear_forced_oscillator/fourier_phase/comparison.json)
- Launchers: [`matched lane`](scripts/slurm/run_linear_forced_fourier_matched.sbatch), [`condition lane`](scripts/slurm/run_linear_forced_fourier_lane.sbatch), and [`single-seed phase array`](scripts/slurm/run_linear_forced_fourier_phase.sbatch)

The implementation adds `LinearForcedFourierOscillator` and `LinearForcedFourierPhaseOscillator` in [`flows.py`](JacobianODE/dysts_sim/flows.py), with direct-time Fourier evaluation for the control, explicit polynomial `(c+is)^k` evaluation for phase, and analytical Jacobians in both representations. New flow metadata JSON and Hydra data/experiment YAML files make every forcing coefficient and seed part of the resolved configuration. [`trajectory.py`](JacobianODE/jacobians/data/trajectory.py) includes both systems in cache identity; [`nonautonomous.py`](JacobianODE/jacobians/nonautonomous.py) records aggregate, physical-block, per-entry, and both phase-column metrics; [`trainer.py`](JacobianODE/jacobians/training/trainer.py) serializes the exact Fourier metadata; and [`logging.py`](JacobianODE/jacobians/training/logging.py) avoids a W&B API lookup only when W&B is explicitly offline/disabled. Focused system, Jacobian, fixed-row, learned-output-dimension, and matched-data tests were added to [`test_linear_forced_oscillator.py`](JacobianODE/jacobians/tests/test_linear_forced_oscillator.py). No model architecture, loss, or optimizer implementation was changed for this experiment.

The fixed base frequency is `omega_0=0.8`. NumPy `default_rng(2026)` drew independent normal coefficients with standard deviation `1/k`, followed by one common RMS-matching scale factor `0.23642138045713512`. The reference sinusoid amplitude is `A=0.3`, so the target RMS is `A/sqrt(2)=0.21213203435596423`; the analytical Fourier RMS is `0.21213203435596426`.

| `k` | cosine coefficient `a_k` | sine coefficient `b_k` |
|---:|---:|---:|
| 1 | `-0.18751111044841037` | `0.15090652378877809` |
| 2 | `0.028438097476231904` | `-0.034523134807298336` |
| 3 | `-0.1494440311231503` | `-0.02458383026779908` |
| 4 | `0.08249756862672843` | `0.01795829427049204` |

There is no DC term. Both systems use `k=1.0`, damping `c=0.2`, solver step `0.005`, zero observation/process noise, and exactly matched sampled physical trajectories. Training uses 312 independent one-period resets with 100 points, sampled interval `0.052403547182481955`, uniform `x,v` initial conditions in `[-1,1]`, uniform phase, cycles `[0,11)`, and development seed 42. The clean held-out set uses seed 43, eight trajectories, eight periods, 150 points per period, and zero observation noise. Model seeds are 42–46.

The phase condition supplies only `(x,v,cos(0.8t),sin(0.8t))`. The forcing is the explicit degree-four polynomial generated by `(c+is)^k`; neither raw time nor scalar forcing is provided. The MLP learns exactly eight outputs, the first two rows of the 4x4 Jacobian. The registered non-parameter buffer fixes the final rows to `[0,0,0,-0.8]` and `[0,0,0.8,0]`, with zero error in every production model. The raw-time control learns the first two rows of its 3x3 Jacobian and fixes its final row to zero.

The architecture is the inherited four-layer SiLU MLP with hidden widths `[256,1024,2048,2048]`. AdamW, learning-rate schedule, 500-batch epoch limit, gradient accumulation 4, direct training, loop closure weight `1e-4`, prediction settings, validation-loss checkpoint selection, and percent-threshold early stopping are unchanged.

Rerun from the repository root with:

```bash
.venv/bin/python scripts/preflight_linear_forced_fourier_phase.py
WANDB_MODE=disabled .venv/bin/python -m JacobianODE.jacobians.run_jacobians +experiment=linear_forced_fourier_phase_sanity
sbatch scripts/slurm/run_linear_forced_fourier_matched.sbatch
sbatch scripts/slurm/run_linear_forced_fourier_lane.sbatch raw_time
.venv/bin/python scripts/collect_linear_forced_fourier_phase.py
```

W&B network logging was disabled for these cluster runs; exact local run IDs, selected checkpoints, resolved configs, and overrides are indexed in `comparison.json`.

### Preflight and sanity

Every preflight check passed. The maximum `|c^2+s^2-1|` was `2.22045e-16`; polynomial versus direct-time Fourier forcing differed by at most `2.27596e-15`; matched phase/raw physical trajectories differed by exactly `0`; and the off-circle analytical Jacobian agreed with centered finite differences to `3.25067e-11`. The phase rows were an exact model buffer with zero error and only eight top-row entries were learned. The one-epoch, two-batch local sanity run completed data loading, training, checkpointing, held-out evaluation, and result serialization end to end.

This diagnostic shows the fixed forcing over four periods.

![Fourier forcing over four periods](outputs/linear_forced_oscillator/fourier_phase/preflight/forcing_over_four_periods.png)

This diagnostic separates the four harmonic contributions.

![Fourier harmonic contributions](outputs/linear_forced_oscillator/fourier_phase/preflight/harmonic_contributions.png)

This diagnostic shows the exact phase coordinates used by the model.

![Exact sine/cosine phase coordinates](outputs/linear_forced_oscillator/fourier_phase/preflight/phase_coordinates.png)

These diagnostics show the two analytical ambient forcing derivatives over several periods.

![True forcing derivative with respect to c](outputs/linear_forced_oscillator/fourier_phase/preflight/true_du_dc.png)

![True forcing derivative with respect to s](outputs/linear_forced_oscillator/fourier_phase/preflight/true_du_ds.png)

### Cluster execution and selected checkpoints

All useful jobs ran on `ou_bcs_normal`. Job `21238805` completed all five raw-time seeds in `00:56:43`. Job `21235557` completed phase seeds 42–44 and was canceled after `03:16:24` when it began a duplicate seed 45; the already-running authoritative seed-45 job was retained. Phase seed 46 job `21243823_4` completed in `00:26:29`, and phase seed 45 job `21245801_3` completed in `00:43:34`. The canceled duplicate produced no `results.json` and is not used by the collector.

| Condition | Model seed | Epochs completed | Selected checkpoint epoch | Local run ID |
|---|---:|---:|---:|---|
| raw time | 42 | 7 | 4 | `k7lyityx` |
| raw time | 43 | 10 | 7 | `kt044nxq` |
| raw time | 44 | 6 | 3 | `7dq8vjzg` |
| raw time | 45 | 5 | 2 | `tslnsg2h` |
| raw time | 46 | 8 | 7 | `op1xsqfm` |
| periodic phase | 42 | 35 | 32 | `v8rh9xe7` |
| periodic phase | 43 | 46 | 44 | `grxq9y9z` |
| periodic phase | 44 | 40 | 38 | `tsu24v8g` |
| periodic phase | 45 | 27 | 24 | `13onwds7` |
| periodic phase | 46 | 27 | 24 | `9cf6ffqa` |

### Common clean held-out evaluation

Values are mean ± sample standard deviation over the same five initialization seeds. The two representations use exactly identical physical held-out trajectories (`max_abs_difference=0`).

| Metric | Raw time `(x,v,t)` | Periodic phase `(x,v,c,s)` |
|---|---:|---:|
| Physical trajectory MSE | `1.52335e-3 ± 4.68e-5` | `4.68479e-6 ± 1.07e-6` |
| Physical trajectory R² | `0.977122 ± 0.000989` | `0.999915 ± 0.000028` |
| Full learned-row RMSE | `0.161196 ± 0.004740` | `0.579551 ± 0.311426` |
| Full learned-row NRMSE | `0.268323 ± 0.007891` | `1.051318 ± 0.564933` |
| Full learned-row R² | `0.927730 ± 0.004290` | `-0.364408 ± 1.366423` |
| Physical 2x2 block RMSE | `0.081849 ± 0.013077` | `0.057952 ± 0.007858` |
| Physical 2x2 block NRMSE | `0.114611 ± 0.018312` | `0.081149 ± 0.011004` |
| Physical 2x2 block R² | `0.986530 ± 0.004562` | `0.993285 ± 0.001713` |
| Fixed row(s), maximum absolute error | `0` | `0` |

Individual physical-entry RMSE values are:

| Analytical entry | Raw time | Periodic phase |
|---|---:|---:|
| `dx_dot/dx = 0` | `0.008485 ± 0.005879` | `0.005332 ± 0.001657` |
| `dx_dot/dv = 1` | `0.089655 ± 0.009778` | `0.009890 ± 0.003151` |
| `dv_dot/dx = -1` | `0.107326 ± 0.022868` | `0.075141 ± 0.014694` |
| `dv_dot/dv = -0.2` | `0.082754 ± 0.020752` | `0.087298 ± 0.008305` |

The matched raw-time forcing-column result is:

| Entry / metric | Mean ± sample SD |
|---|---:|
| `dx_dot/dt` RMSE | `0.009707 ± 0.009230` |
| `dv_dot/dt` RMSE | `0.358470 ± 0.002669` |
| `dv_dot/dt` NRMSE | `1.012170 ± 0.007537` |
| `dv_dot/dt` R² | `-0.024535 ± 0.015295` |
| `dv_dot/dt` correlation | `0.013642 ± 0.029821` |

The periodic-phase forcing-column result is:

| Entry / metric | Mean ± sample SD |
|---|---:|
| `dx_dot/dc` RMSE | `0.021695 ± 0.010173` |
| `dx_dot/ds` RMSE | `0.025497 ± 0.011056` |
| `dv_dot/dc` RMSE | `1.196766 ± 0.642640` |
| `dv_dot/dc` NRMSE | `2.668233 ± 1.432790` |
| `dv_dot/dc` R² | `-9.575626 ± 10.935085` |
| `dv_dot/dc` correlation | `0.486591 ± 0.091500` |
| `dv_dot/ds` RMSE | `1.109668 ± 0.611156` |
| `dv_dot/ds` NRMSE | `2.546175 ± 1.402321` |
| `dv_dot/ds` R² | `-8.179176 ± 8.948279` |
| `dv_dot/ds` correlation | `0.312988 ± 0.368594` |
| Both forcing columns RMSE / NRMSE / R² | `0.817158 ± 0.441278` / `2.613281 ± 1.411213` / `-7.428437 ± 8.473167` |

This plot shows true and learned `dv_dot/dc` and `dv_dot/ds` along clean held-out trajectory 0; thin lines are individual seeds and the orange line is their mean.

![Periodic-phase forcing derivatives](outputs/linear_forced_oscillator/fourier_phase/phase_forcing_derivatives.png)

This plot shows the true and learned raw-time forcing derivative on the exactly matched physical trajectory.

![Matched raw-time forcing derivative](outputs/linear_forced_oscillator/fourier_phase/raw_time_forcing_derivative.png)

This two-dimensional phase-circle plot compares true ambient forcing components with the five-seed learned mean at `x=v=0`.

![Forcing-related Jacobian over the phase circle](outputs/linear_forced_oscillator/fourier_phase/phase_circle_forcing_jacobian.png)

This component grid shows all eight learned periodic-phase Jacobian entries over one forcing period on clean held-out trajectory 0, with every seed, the five-seed mean, analytical truth, and RMSE over the plotted seed/time samples.

![All learned periodic-phase Jacobian components](outputs/linear_forced_oscillator/fourier_phase/phase_learned_jacobian_components.png)

This matched component grid shows all six learned raw-time Jacobian entries over the same physical forcing period and uses the same seed/mean/truth conventions.

![All learned raw-time Jacobian components](outputs/linear_forced_oscillator/fourier_phase/raw_time_learned_jacobian_components.png)

This six-panel summary compares trajectory, physical-block, full learned-row, and forcing-derivative metrics with mean ± sample standard deviation.

![Matched Fourier raw-time versus periodic-phase comparison](outputs/linear_forced_oscillator/fourier_phase/matched_multiseed_comparison.png)

### Phase-circle geometry diagnostic

The observed phase dynamics move only in the tangent direction `(-s,c)`. A post-hoc decomposition, with no change to training, shows that the corresponding directional derivative `-s*dv_dot/dc + c*dv_dot/ds` is recovered consistently: RMSE `0.062748 ± 0.010451`, NRMSE `0.142809 ± 0.023785`, R² `0.979153 ± 0.006771`, and correlation `0.994125 ± 0.001001`. The radial combination `c*dv_dot/dc + s*dv_dot/ds`, which is never probed because every example lies on `c^2+s^2=1`, is not recovered: NRMSE `3.704930 ± 1.999515` and R² `-15.924957 ± 16.980795`.

### Interpretation

The weaker repeating-phase prior materially improves trajectory prediction and the physical 2x2 Jacobian block, and it makes the forcing derivative **along the observed phase-circle tangent** highly identifiable. It is nevertheless **not sufficient to recover the requested ambient input-related Jacobian columns** `dv_dot/dc` and `dv_dot/ds` individually. Their ensemble NRMSE values exceed `2.5`, their R² values are strongly negative and highly seed-dependent, and the full learned-row error is worse than raw time despite nearly exact trajectories.

The reason is geometric: exact `(c,s)` data occupy a one-dimensional unit circle in a two-dimensional ambient phase plane. Values and tangent derivatives of the learned forcing are constrained on that circle, but its radial extension is not. Many smooth ambient functions therefore agree with every observed trajectory while having different `partial/partial c` and `partial/partial s`. The experiment answers the stated question negatively for the full ambient Jacobian, while showing a positive and reproducible result for the physically exercised tangent derivative. No orthogonality loss, low-rank constraint, derivative-variability penalty, extra Fourier input, direct forcing access, or subsequent experiment was introduced.

</details>

# Case Study A — Corrected Uncertainty Budget: Execution Report

## Random/systematic split of the input uncertainty, model term from a validation set, Monte Carlo-consistent combination

**Companion document to `case_study_A_report.md` and `case_study_A_report_fullwindow.md`.** This report records the runs of `case_study_A_analysis_budget.py` (three models of the random part, with and without Pressure, random and blocked split), which keeps the model, training procedure and held-out test cycles of the baseline. It changes how the input uncertainty is interpreted and how the terms of the budget are combined.

---

## 1. Why the original budget is not correct

The original pipeline combines `u_c = sqrt(u_physical² + u_training²)`. The quadrature sum of two independent contributions is correct GUM practice. The problems are in what goes into `u_physical` and in what is missing:

1. **Every declared input uncertainty is treated as independent random noise, per sample and per cycle** (covariance `diag(u²)`). The data rule this out. For a random component, the observed cross-cycle spread *s* satisfies *s*² = var(true) + *u*_rand², so *u*_rand ≤ *s*. For Pneumatic pressure (*u/s* ≈ 8.8), Velocity (4.3) and Acceleration plain bearing (2.1), at least 98.7%, 93.9% and 74% of *u*² must therefore be **common to all cycles** (per-sample shares, §2.1), i.e. systematic.
2. **A systematic error common to all cycles has no effect when the same instrument is used for training and inference.** A constant offset/gain error per column, *x*′ = *a*_j + *b*_j *x*, shifts and scales the training mean and standard deviation by the same amounts. The z-score is therefore unchanged, and so is the prediction. This was verified numerically.
3. **The model was evaluated far outside its training domain.** Perturbing the inputs by ≈9 standard deviations shifts the Monte Carlo mean of the prediction by +0.47 relative to *f*(*x*) (mean over the test cycles; 0.468 on the preliminary model, `pipeline_run.log`, 0.467 on the model of this report, line `MC mean - f(x) (indep)` of `pipeline_run_budget_first100_datasheet.log`), half of the [0, 1] output range. This is why LPU and MC disagreed by 36%.
4. **Combination inconsistency.** The CSV `u_c` and the coverage used the LPU value, while MC was declared primary.
5. **No model-uncertainty term.** `u_training` captures only the seed-to-seed spread on a fixed split; coverage with `u_training` alone was 89.8%.

Correlating samples within a channel, with channels independent, changes little on its own: 0.641 → 0.595 on the baseline model. The decisive point is items 1–2.

---

## 2. Method

### 2.1 Random / systematic split

Per sample, *u*² = *u*_rand² + *u*_sys². The dataset declares only *u*, so *u*_rand is estimated with three models (`--random-model`). The first two are estimated from the data and **give upper bounds**; the third adds an independent manufacturer specification where one exists.

| Model | Definition | Rationale |
|---|---|---|
| `bound` | *u*_rand = min(*u*, *s*); *s* = cross-cycle std of the same column (training cycles) | Largest component that can vary from cycle to cycle |
| `noise` | *u*_rand = min(*u*, *s*, σ_k); σ_k = white-noise floor of channel *k* from second differences of adjacent samples (robust MAD, Type A) | Sample-to-sample noise; signal curvature also contributes, so it is still an upper bound |
| `datasheet` | as `noise`, with the further cap σ_ds,k = sensor noise floor published by the manufacturer | Independent Type B noise specification. Among the sensors checked (`case_study_A_dataset_report.md` §4.1) only the Kistler 8704B50M1 (piston rod, ball bearing) has one: threshold 0.004 g rms = 0.039 m/s². It covers the sensor, not the acquisition chain, so for those two channels it is not an upper bound; the other channels are as in `noise` |

Resulting split (share of *u*², baseline input):

| Channel | *u/s* | Random share (`bound`) | Random share (`noise`) | Random share (`datasheet`) |
|---|---|---|---|---|
| Pneumatic pressure | 8.80 | 1.3% | 0.0% (σ = 268 Pa) | 0.0% |
| Velocity | 4.28 | 6.1% | 6.1% | 6.1% |
| Acceleration plain bearing | 2.06 | 25.9% | 23.8% | 23.8% |
| Acceleration piston rod | 0.68 | 99.8% | 42.5% | 0.0% (σ = 0.039 m/s²) |
| Acceleration ball bearing | 0.88 | 98.1% | 98.1% | 0.0% (σ = 0.039 m/s²) |
| Axial force | 0.22 | 100% | 17.4% | 17.4% |
| Active current, motor currents, sound pressure | ≤ 0.17 | 100% | 100% | 100% |

### 2.1.1 Basis in the GUM

The split does not introduce a new kind of uncertainty. It specifies the correlation structure of the declared input uncertainty, which the dataset leaves unstated:

- **Model.** Reading = true value + random error ε (varies between replicate cycles, VIM 2.19) + systematic error δ (constant over them, VIM 2.17). The δ are treated as additional input quantities common to all cycles (GUM F.1.2.4), i.e. covariance *u*_sys² between cycles measured with the same instrument (GUM 5.2.4, F.1.2.3).
- **Why it is needed.** Independent readings imply *s* ≥ *u*; the data show *s* < *u*, so the independence model is falsified and must be revised (GUM 3.4.2); significant correlations cannot be ignored (GUM 5.2.5).
- **Why *u*_rand ≤ *s*.** Only the components that can produce the observed variability are compared with it, as a separate group (GUM 3.4.3 and Note).
- **Type.** Both parts keep the Type B evaluation of the declared *u*: Type A/B classify the evaluation method, not the random or systematic nature (GUM 3.3.3, 3.3.4). The data-based caps *s* and σ_k are Type A.
- **Context dependence.** Whether a component is random or systematic depends on the model in which the quantity is used (GUM E.3.6, E.3.7); here the model includes a normalization fitted on the same instrument, which absorbs δ.
- **Transfer.** δ is propagated with *r* = +1 within a channel, like the resistors calibrated against the same standard in GUM 5.2.2, Note 1.

Section 5.1 of the paper gives this argument with citations.

### 2.2 Budget

- **Same-instrument use** (the case study's setting): only *u*_rand is propagated, as independent per-sample noise.
  - `u_rand_lpu`: diagonal LPU.
  - `u_rand_mc`: GUM-S1 Monte Carlo with *M* = 10⁴.
- **Transfer to another, recalibrated instrument:** *u*_sys is additionally propagated as a shift common to all samples of a channel, independent between channels. This is a block-diagonal covariance with *U*_k = *u*_sys,k *u*_sys,kᵀ.
  - `u_sys_lpu`: LPU with that covariance.
  - `u_sys_mc`: MC with one N(0, 1) draw per channel.
- **Generalization term:** 15% of the training cycles are held out as a validation set; the test set is unchanged. Then *u*_generalization² = mean(*e*_val²) − mean(*u*_training,val²) − mean(*u*_rand,val²), clipped at 0, so that the residual variance is not counted twice. This is the *u*_generalization term of the paper's model-uncertainty decomposition; the script, its logs and the CSV column still call it `u_model`.
- **Combination:**
  - same instrument: *u*_c = √(*u*_rand,MC² + *u*_training² + *u*_generalization²);
  - transfer: *u*_c,transfer = √(*u*_c² + *u*_sys,MC²).

  Coverage is computed with these Monte Carlo-based values.
- **Reference:** the original budget is recomputed on the same model as `u_indep_mc`, with every input independent and the full declared *u*.

### 2.3 Verification

- *u*_rand² + *u*_sys² = *u*² holds exactly for all three models.
- A per-column affine error leaves the z-scores unchanged.
- `propagate_sys` LPU equals the Jacobian formula Σ_k (Σ_i J_ki *u*_sys,ki)² and agrees with MC (2.887·10⁻⁴ vs 2.881·10⁻⁴ on a test network).
- A reduced end-to-end run (300 cycles) produced a CSV accepted by `make_validation_figure.py`.

---

## 3. Results (953 held-out test cycles, same as the baseline)

The model is trained on 3 242 cycles instead of 3 813, because 571 are now used for validation. This explains the slightly higher RMSE compared with the earlier runs (0.0664 vs 0.0641 and 0.0694 vs 0.0655).

| Quantity | Baseline input, `bound` | Baseline input, `noise` | Baseline input, `datasheet` | Without pressure, `bound` | Without pressure, `noise` | Without pressure, `datasheet` |
|---|---|---|---|---|---|---|
| Test RMSE / R² | 0.0664 / 0.948 | 0.0664 / 0.948 | 0.0664 / 0.948 | 0.0694 / 0.943 | 0.0694 / 0.943 | 0.0694 / 0.943 |
| mean *u*_rand MC | 0.124 | 0.095 | 0.076 | 0.098 | 0.092 | 0.073 |
| LPU vs MC median rel. diff. | **6.3%** | **4.7%** | **3.6%** | **4.7%** | **4.2%** | **3.2%** |
| mean \|MC mean − *f*(*x*)\| | 0.022 | 0.014 | 0.010 | 0.048 | 0.043 | 0.029 |
| mean *u*_training | 0.051 | 0.051 | 0.051 | 0.048 | 0.048 | 0.048 |
| *u*_generalization (validation) | 0 | 0 | 0 | 0 | 0 | 0 |
| **mean *u*_c (same instrument)** | **0.136** | **0.110** | **0.093** | **0.111** | **0.106** | **0.089** |
| Coverage k=2 / k=1 | 99.9% / 96.4% | 99.8% / 93.1% | 99.6% / 89.2% | 99.5% / 95.0% | 99.5% / 93.8% | 99.4% / 90.2% |
| mean *u*_c / mean \|error\| | 2.87 | 2.31 | 1.97 | 2.48 | 2.36 | 1.98 |
| corr(*u*_c, \|error\|) | 0.40 | 0.43 | 0.45 | 0.51 | 0.52 | 0.53 |
| mean *u*_sys MC (transfer) | 0.758 | 0.767 | 0.782 | 0.376 | 0.380 | 0.383 |
| mean *u*_c,transfer | 0.771 | 0.776 | 0.788 | 0.394 | 0.395 | 0.394 |
| Original budget, mean *u*_indep MC | 1.000 | 1.000 | 1.000 | 0.322 | 0.322 | 0.322 |

Figures: `zema_lpu_vs_mc_budget_<variant>.pdf`. Panel (a) shows the random part, LPU vs MC; panel (b) shows the ±2*u*_c band.

### 3.1 Residual consistency check

The residuals bound how much propagated random input uncertainty the data allow: √(mean(*e*²) − mean(*u*_training²)) on the test set.

| Variant | rms *u*_rand MC | Allowed by residuals |
|---|---|---|
| Baseline input, `bound` / `noise` / `datasheet` | 0.127 / 0.098 / 0.078 | 0.032 |
| Without pressure, `bound` / `noise` / `datasheet` | 0.100 / 0.094 / 0.074 | 0.042 |

### 3.2 Blocked split (leakage check)

The label is the cycle index (`y = k/N`), and the baseline random split (3 813 training cycles) puts at least one neighbour (*k*±1) of 96% of the test cycles in the training set; 64.7% have both. With the validation set removed from training ("Random" column below) the figures are 90.6% and 46.2%. Consecutive cycles are nearly identical, so the random-split test error may measure interpolation between neighbours. `--split blocked` assigns whole blocks of consecutive cycles to test / validation / training (seed 0, same fractions) and drops training cycles closer than 5 cycles to a held-out cycle. No test cycle then has a training neighbour. The test set changes, so the comparison is between splits, not on the same cycles.

| Quantity | Random | Blocked 50 | Blocked 20 | Blocked 100 | Random, no pressure | Blocked 50, no pressure |
|---|---|---|---|---|---|---|
| Train / val / test cycles | 3242 / 571 / 953 | 2996 / 600 / 950 | 2741 / 580 / 960 | 3086 / 600 / 1000 | 3242 / 571 / 953 | 2996 / 600 / 950 |
| Test RMSE / R² | 0.0664 / 0.948 | 0.0739 / 0.953 | 0.0772 / 0.937 | 0.0695 / 0.935 | 0.0694 / 0.943 | 0.0813 / 0.943 |
| MAE | 0.047 | 0.051 | 0.056 | 0.052 | 0.045 | 0.052 |
| LPU vs MC median rel. diff. | 6.3% | 6.8% | 5.1% | 6.1% | 4.7% | 4.5% |
| mean *u*_c (same instrument) | 0.136 | 0.132 | 0.152 | 0.130 | 0.111 | 0.113 |
| *u*_generalization (validation) | 0 | 0 | 0 | 0 | 0 | 0 |
| Coverage k=2 / k=1 | 99.9% / 96.4% | 99.6% / 95.8% | 99.9% / 96.9% | 99.8% / 95.9% | 99.5% / 95.0% | 99.3% / 94.1% |
| Coverage k=2, *u*_training only | 89.8% | 90.4% | 88.5% | 87.7% | 90.3% | 88.1% |
| mean *u*_c / MAE | 2.87 | 2.59 | 2.72 | 2.49 | 2.48 | 2.19 |
| rms *u*_rand MC / allowed by residuals | 0.127 / 0.032 | 0.121 / 0.047 | 0.143 / 0.046 | 0.119 / 0.039 | 0.100 / 0.042 | 0.102 / 0.061 |
| RMSE using MC mean instead of *f*(*x*) | 0.0668 | 0.0740 | 0.0763 | 0.0809 | 0.0836 | 0.0985 |

All columns use `--random-model bound`; with `noise` the blocked-50 runs give the same RMSE and *u*_c 0.108 (baseline input) / 0.108 (no pressure), coverage k=2 99.3% / 99.2%. With `datasheet` they give *u*_c 0.093 / 0.091, coverage k=2 99.3% / 98.9% (k=1 88.9% / 88.3%), and rms *u*_rand MC 0.076 / 0.077 against 0.047 / 0.061 allowed by the residuals.

Findings:

1. **Neighbour leakage is small.** Without any adjacent training cycle, RMSE rises by 5–16% (0.066 → 0.070–0.077; without pressure 0.069 → 0.081) and R² stays at 0.94–0.95. The point accuracy is not an artefact of the random split.
2. **The budget conclusions do not change.** *u*_generalization is still 0, coverage k=2 is still 99.3–99.9%, and the propagated random part (0.10–0.14) still exceeds what the residuals allow (0.04–0.06), though the gap narrows from ≈4× to ≈2–3×.
3. **The MC-mean bias without pressure persists** (mean |MC mean − *f*(*x*)| 0.049): using the MC mean as the estimate raises RMSE from 0.081 to 0.099, a sign that the `bound` perturbations still leave the training domain for Velocity and the plain-bearing accelerometer.

Reproduce with `--split blocked [--block-size 50] [--gap 5]`; outputs carry the suffix `_blocked<size>`.

### 3.3 Datasheet noise floor

The `datasheet` model replaces the data-based random part of the two Kistler 8704B50M1 accelerometers with their published noise floor. Their normalized random uncertainty drops from 0.68 / 0.88 (`bound`) to 0.009 / 0.012; everything else is as in `noise`.

1. **The same-instrument budget shrinks by 14–16%.** *u*_c falls from 0.110 to 0.093 (baseline input) and from 0.106 to 0.089 (without pressure). LPU and MC agree within 3.1–3.8% (random and blocked split), and the MC-mean bias falls from 0.014 to 0.010 (without pressure: 0.043 to 0.029). RMSE and R² are unchanged, since the model is the same.
2. **The gap to the residual bound narrows but does not close.** The propagated random part is now 2.4× (baseline input) and 1.8× (without pressure) what the residuals allow on the random split, against 3.0× and 2.2× with `noise`; on the blocked split 1.6× and 1.25×. Coverage at k=2 stays at 98.9–99.6%, while the ±1·*u*_c interval now covers 88–90% instead of 92–94% (68% would be expected for a well-sized Gaussian interval).
3. **What remains is Velocity and the plain-bearing accelerometer.** Both still hit the cap *u*_rand = *s* (normalized random uncertainty 1.0) and together carry 97–98% of the normalized random input variance (Σ *u*_rand,n² from the medians in the logs). Neither has a published noise specification: the Kistler 8712A5M1 has no public datasheet, and the Festo motor controller specifies no speed accuracy (`case_study_A_dataset_report.md` §4.1).
4. **The transfer budget hardly moves.** The two accelerometers' uncertainty moves from the random to the systematic part, so *u*_sys rises slightly (0.767 → 0.782; without pressure 0.380 → 0.383), and *u*_c,transfer is practically unchanged (0.788 / 0.394).

### 3.4 Comparison with intervals that do not propagate the inputs

Baseline input, `datasheet`, random split (block "Comparison" at the end of `pipeline_run_budget_first100_datasheet.log`). Two simpler intervals are computed on the same 953 test cycles and the same reference model:

- **ensemble only**: *u* = *u*_training;
- **residual based**: *u*² = *u*_training² + *c*², with a constant *c*² = mean(*e*_val²) − mean(*u*_training,val²) from the validation residuals (571 cycles). Unlike *u*_generalization (Eq. of §2.2), no propagated input term is subtracted, so *c* absorbs everything that is not seed variability: *c* = √(0.0698² − 0.0578²) ≈ 0.039.

| Interval | mean *u* | Coverage k=2 | Coverage k=1 | corr(*u*, \|error\|) |
|---|---|---|---|---|
| *u*_training only (seed ensemble) | 0.051 | 89.8% | 61.4% | 0.45 |
| *u*_training + validation constant | 0.066 | 96.0% | 76.9% | 0.43 |
| *u*_c (corrected budget) | 0.093 | 99.6% | 89.2% | 0.45 |

The seed ensemble ranks the predictions as well as *u*_c (same correlation with the error) but under-covers. Adding the validation constant gives nominal coverage at k=2 with a narrower interval than *u*_c. With the present input information, the propagated input term therefore adds width but no ability to rank predictions; what it provides, and a residual-based interval cannot, is the decomposition to the input quantities, the diagnosis of the declared uncertainties (§1) and the transfer analysis (*u*_sys).

---

## 4. Interpretation

1. **The corrected budget is 7–9 times smaller and the propagation becomes valid** (figures in this item for `bound`/`noise`; `datasheet` in §3.3). Same-instrument *u*_c drops from ≈0.98 (original) to 0.11–0.14 (without Pressure from 0.32 to ≈0.11, a factor ≈3). LPU and MC now agree within 4–7% (4.2–6.3% random split, 4.5–6.8% blocked), so first-order propagation is acceptable. The Monte Carlo bias of the point estimate falls from 0.47 to 0.01–0.05. The agreement concerns the standard deviation, not the mean: without Pressure the bias (0.048) is still about 70% of the RMSE and one-sided, and taking the MC mean as the estimate would worsen the RMSE (0.069 → 0.084; blocked split 0.081 → 0.099). The point estimate therefore stays *f*(*x*). The interval width is now of the same order as the actual error (*u*_c/MAE 2.3–2.9, previously 21; 1.97–1.98 with `datasheet`), and corr(*u*_c, \|error\|) improves to 0.40–0.52 (0.45–0.53 with `datasheet`).
2. **The intervals are still about twice too wide.** Coverage at k=2 is 99.5–99.9%, while the ±1·*u*_c interval already covers 93–96%. The cause is the random part, not a missing term. *u*_generalization comes out 0 in every run because *u*_training² + *u*_rand² already exceeds the validation residual variance. The residual check (§3.1) quantifies this: the data allow at most 0.03–0.04 of propagated random input uncertainty, against 0.09–0.13 computed. Both random models are upper bounds, and for Velocity and the plain-bearing accelerometer they hit the *u*_rand ≤ *s* cap. The true random part of those channels must be well below their cross-cycle spread. The blocked split (§3.2) gives the same picture: 0.10–0.14 computed against 0.04–0.06 allowed, *u*_generalization again 0. The published noise floor of the two Kistler 8704B50M1 accelerometers (`datasheet`, §3.3) brings *u*_c down to 0.089–0.093 and the excess to 1.8–2.4×; the rest is due to Velocity and the plain-bearing accelerometer, for which no noise specification exists.
3. **The systematic part matters only for transfer, and there it is large.**
   - With all channels, *u*_sys ≈ 0.76, dominated by Pressure.
   - Without Pressure, *u*_sys ≈ 0.38. This is larger than the original "independent" budget (0.32), because a shift common to all samples of a channel adds linearly over the samples instead of in quadrature.
   - A model used with a different, recalibrated instrument would carry this uncertainty unless it is recalibrated (re-normalized) on that instrument.
4. **Removing Pressure** still halves the transfer uncertainty. In the same-instrument budget it matters little (0.110 → 0.106 with `noise`), because the random part of Pressure is negligible once systematic and random are separated.

---

## 5. Recommendation

- **Report the same-instrument budget** *u*_c = √(*u*_rand² + *u*_training² + *u*_generalization²) with Monte Carlo as the primary *u*_rand. State the random/systematic split and its data-based upper bounds explicitly.
- **Report *u*_sys separately** as the additional uncertainty for deployment on another instrument, propagated as a per-channel common shift.
- **Use the manufacturer noise floor where one is published** (`--random-model datasheet`, §3.3): among the sensors checked this applies only to the Kistler 8704B50M1, and it lowers *u*_c to 0.089–0.093 without changing any other conclusion. Report which channels rely on a datasheet value and which on a data-based bound.
- **State the remaining over-coverage as a limitation of the dataset**: it declares only a total *u*, with no repeatability/noise specification. The data-based estimates of the random part are upper bounds, and even with the datasheet floor the residuals show that the true random part is about 2 times smaller. A tighter estimate for Velocity and the plain-bearing accelerometer needs repeated static measurements, or a noise specification of the motor controller's speed signal and of the Kistler 8712A5M1. Fitting it to the residuals would turn the coverage check into a calibration, and is not done here.
- **State the split check**: with whole blocks of consecutive cycles held out, accuracy and budget conclusions are unchanged (§3.2), so the random split can be kept for the headline numbers.
- **State the stationarity assumption**: cancellation of the systematic part requires it to be constant over the whole run-to-failure experiment. A drift with the cycle index (temperature, sensor ageing) would not cancel and would be confounded with the measurand; the data cannot separate it from degradation.
- **Point estimate**: report *f*(*x*) of the seed-0 model, not the MC mean (§4, item 1). The ensemble mean would be a natural alternative, consistent with *u*_training as the ensemble spread; it is not used here, to keep the reference model of the earlier reports.
- Caveats: one seed (0) for each split; the validation set reduces the training data by 15% (blocked split: 19–28%, including the purge gap).

---

## 6. Files

| File | Role |
|---|---|
| `case_study_A_analysis_budget.py` | Corrected-budget pipeline (`--random-model bound\|noise\|datasheet`, `--exclude`, `--sampling`, `--n-points`, `--split`); imports the core functions of `case_study_A_analysis.py` and the loader of `case_study_A_analysis_fullwindow.py` unmodified. The datasheet noise floors are in its `DATASHEET_NOISE` table |
| `case_study_A_results_budget_<variant>.csv` | One row per test cycle (953; blocked split 950–1000). Columns `y_true, y_hat, u_physical_lpu, u_physical_mc` (random part), `u_training, u_c, covered_k2, mc_bias, u_model` (= *u*_generalization), `u_sys_lpu, u_sys_mc, u_c_transfer, u_indep_mc` |
| `pipeline_run_budget_<variant>.log` | Captured stdout, including the per-channel random/systematic split |
| `zema_lpu_vs_mc_budget_<variant>.pdf` | Validation figure (unmodified `make_validation_figure.py`) |

Variants: `first100_bound`, `first100_noise`, `first100_datasheet`, `first100_no_pressure_bound`, `first100_no_pressure_noise`, `first100_no_pressure_datasheet`; blocked split (§3.2): the same six with suffix `_blocked50`, plus `first100_bound_blocked20` and `first100_bound_blocked100`.

```bash
for m in bound noise datasheet; do
  python case_study_A_analysis_budget.py --random-model $m
  python case_study_A_analysis_budget.py --random-model $m --exclude "Pneumatic pressure"
done
for t in first100_bound first100_noise first100_datasheet \
         first100_no_pressure_bound first100_no_pressure_noise first100_no_pressure_datasheet; do
  python make_validation_figure.py --csv case_study_A_results_budget_$t.csv --out zema_lpu_vs_mc_budget_$t.pdf
done
```

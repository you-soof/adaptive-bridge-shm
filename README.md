# Adaptive Bridge SHM

## Phase 1 · Temperature compensation on the KW51 railway bridge

Can a baseline fitted before an intervention explain temperature-related modal frequency variation on later pre-intervention dates? How do residuals from that fixed baseline behave during and after the retrofit?

This project investigates environmental compensation and structural condition monitoring in long-term bridge monitoring systems. It extends previous research on explainable deep learning for structural health monitoring using the Z24 bridge benchmark toward the distinct challenge of environmental variability and structural interventions. The KW51 railway bridge dataset provides tracked modal properties across varying environmental conditions and a documented strengthening intervention. It extends Shuaib Olalekan Yusuf's Z24 progressive-damage thesis toward a separate problem in long-term monitoring. KW51 provides tracked modes across environmental variation and a documented strengthening intervention. The project treats the intervention as a change in the monitored structural configuration.

## Data and provenance

Download only [trackedmodes.zip](https://zenodo.org/records/3745914/files/trackedmodes.zip?download=1) (12.9 MB) from [Maes & Lombaert, 2020, Zenodo v1.0](https://doi.org/10.5281/zenodo.3745914). The loader checks the published MD5 `5cdb446519d1150228fab51b3a002239`. It reads `trackedmodes/trackedmodes.mat` directly from the archive.

| Field in MATLAB struct `modes` | Shape | Use |
| --- | --- | --- |
| `sdn` | 11,328 | MATLAB serial dates converted to the published hourly grid |
| `f` | 11,328 × 14 | Natural frequencies in Hz, indexed here as modes 01–14 in published column order |
| `xi` | 11,328 × 14 | Damping ratios, inspected for schema |
| `m`, `labels_m` | 11,328 × 14 × 12 and 12 labels | Complex mode shapes and channel labels, inspected for schema |
| `env`, `labels_env` | 11,328 × 11 and 11 labels | Environmental series and their column labels |

The observed labels are `tBD31A`, `rhBD31A`, `tVL`, `rhVL`, `vpVL`, `grVL`, `drVL`, `dnrVL`, `raVL`, `wsVL`, and `wdVL`. We plot the under-deck steel surface temperature and local relative humidity, alongside Vliet Building air temperature and relative humidity. Availability is tabulated for every channel. See [Maes & Lombaert, 2021](https://doi.org/10.1061/(ASCE)BE.1943-5592.0001668) for sensor and intervention metadata.

Data are licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep the original archive and generated data-derived outputs local to this experiment. Preserve attribution and follow that licence when sharing adapted material.

## Experiment design

| Period | Archive time, inclusive | Hourly slots |
| --- | --- | ---: |
| Fit | 2018-10-01 00:00 to 2019-03-30 18:00 | 4,339 |
| Pre-retrofit holdout | 2019-03-30 19:00 to 2019-05-14 23:00 | 1,085 |
| Retrofit | 2019-05-15 00:00 to 2019-09-27 23:00 | 3,264 |
| Post-retrofit | 2019-09-28 00:00 to 2020-01-15 23:00 | 2,640 |

The paper gives retrofit dates from 15 May to 27 September 2019. Both boundary days are assigned to the intervention because the published dates have day precision. The archive grid begins 1 October, one day before the paper's stated campaign start. We retain the supplied grid, keep its timestamps timezone-naive, and take the first 80% of pre-retrofit slots, rounded down, as the fit window.

Each mode gets its own ordinary least squares fit: predicted frequency = intercept + slope × `tBD31A`. One nearby steel surface measurement makes the baseline interpretable, and fixing it before evaluation makes later deviations visible. The reference forecast is the frequency mean of exactly the same training pairs. Both models use complete frequency–temperature training pairs only. Missing observations stay missing, with no interpolation or mode selection from later data.

On matched evaluation pairs, report RMSE, MAE, mean and median residual, residual standard deviation, and descriptive Pearson correlation with temperature. Residual means observed minus predicted. Score both the full observed sample and the subset within each mode's fitted temperature range. The latter reduces reliance on extrapolation, while the two subsets can represent different conditions. The plots also show trailing daily residual medians for bins with at least six pairs. These are descriptive change indicators. Phase 1 has no alarm threshold or calibrated detection-delay estimate.

## Findings from the reference run

- The linear model reduced holdout RMSE in 12 of 14 modes in both the full and temperature-range-restricted comparisons. Modes 3 and 11 had higher holdout RMSE. The comparisons are descriptive and each mode has different pair coverage.
- Mode 6 holdout RMSE was 0.00569 Hz versus 0.00857 Hz for the training mean across 1,076 pairs. Within its training temperature range, its median residual moved from −0.00026 Hz on the holdout to +0.03396 Hz during the retrofit and +0.06133 Hz afterward. Residual temperature correlation remained +0.57 on the in-range holdout.
- There were 61,042 missing frequency cells across all 14 tracks and 9,328 missing environmental cells. The primary temperature channel was missing in 29.4% of training slots. During retrofit, 1,410 of the 3,185 available Mode 6 pairs were outside its fitted temperature range.

The shifts quantify disagreement with the pre-retrofit baseline. Seasonal covariates, incomplete observations, nonlinear temperature response and changes to measurement instrumentation can affect the comparison. Persistence inside the fitted range still leaves these explanations open. Hourly residuals can be serially dependent. The study makes no causal, significance, or damage-classification claim.

**Follow-up hypotheses.** A piecewise temperature response or thermal lag could explain residual dependence. These extensions would need blocked validation within the pre-retrofit period and a fresh evaluation protocol before comparative detection claims.

## Reproduce in VS Code

Open this folder in VS Code, install the Python extension, and create a Python 3.12 environment. The reference run used Python 3.12.16 and the versions in `requirements.txt`. Place the downloaded archive at `data/trackedmodes.zip`; the project creates the output folder.

In the integrated PowerShell terminal on Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:KW51_ARCHIVE = 'data/trackedmodes.zip'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe kw51.py --archive data/trackedmodes.zip
```

On macOS or Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
KW51_ARCHIVE=data/trackedmodes.zip .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python kw51.py --archive data/trackedmodes.zip
```

Use **Python: Select Interpreter** in the VS Code command palette and select the interpreter under `.venv`. To step through the experiment, set breakpoints in `load_kw51`, `split_periods` and `analyse`, then use a debugger configuration with the same `--archive` argument. The archive-backed test runs when `KW51_ARCHIVE` is set. The other tests use synthetic data.

Start with `results/environment.pdf` and `results/mode_06.pdf`. The output contains 15 plots, each as a vector PDF and a 300-dpi PNG, plus `splits.csv`, `available_counts.csv`, `missing_fraction.csv`, `models.csv`, and `metrics.csv`. The source and derived files are kept outside the Git history via `.gitignore`.

## Verification commands

The reference run checked the Zenodo archive with `md5sum`, inspected it with `unzip -l` and SciPy `loadmat`, and then ran these commands with an external data directory:

```bash
KW51_ARCHIVE=/tmp/kw51/trackedmodes.zip python -m unittest discover -s tests -v
python kw51.py --archive /tmp/kw51/trackedmodes.zip --output /tmp/kw51/results
git diff --check
```

## Phase 2 · Piecewise temperature and thermal lag

Run from the repository root with the same archive and Python environment as
Phase 1:

```text
python kw51_phase2.py --archive data/trackedmodes.zip
```

The Phase 1 training period supplies four expanding-window validation folds.
Validation starts at 40%, 55%, 70%, and 85% of its hourly grid. Each validation
block ends where the next begins, and the final block ends at the original
holdout boundary. The original pre-retrofit holdout, retrofit, and post-retrofit
periods are used only after model selection and refitting.

Each mode compares three ordinary least squares models:

- Linear temperature correction, using the same model form as Phase 1.
- Continuous piecewise linear correction with a single knot at the median of
  the temperature observations in the corresponding fit window.
- Linear correction using current temperature and temperature six hours earlier.
  Six hours is a fixed exploratory choice. The lag uses the hourly grid.

All candidates fit and score on identical rows with observed frequency,
current temperature, and six-hour-lagged temperature. This controls for
missing-data differences and changes the sample relative to Phase 1.
The lowest pooled validation RMSE selects the model per mode. The winning
model and matched linear comparator are refitted on all eligible training
rows. Evaluation reports all matched rows and the subset within the observed
training range of each temperature predictor used by the winning model.
The range check is marginal for each predictor. Input coverage and prediction
errors may vary across periods.

Outputs in `results/phase2` include fold boundaries, per-fold and pooled
validation metrics, fitted coefficients, period-level metrics and coverage,
median residual shifts relative to the pre-retrofit holdout, and a Mode 6 plot.

### Reference results

Piecewise regression won on pooled RMSE for seven modes, thermal lag for four,
and linear for three. For Mode 6, the piecewise model's pooled validation
RMSE was 0.008307 Hz versus 0.008347 Hz for the matched linear model, a
difference of about 0.5%. On the in-range pre-retrofit holdout (993 matched
observations), RMSE fell from 0.004993 to 0.004482 Hz. Residual correlation with
current temperature moved from +0.570 to +0.019 on that holdout, while the
absolute correlation was higher for the piecewise model on pooled validation
residuals (0.406 versus 0.236).

| Mode 6 in-range comparison | Matched linear | Piecewise |
| --- | ---: | ---: |
| Median shift during retrofit vs pre-retrofit holdout (Hz) | +0.03423 | +0.02834 |
| Median shift after retrofit vs pre-retrofit holdout (Hz) | +0.06158 | +0.06273 |

The post-retrofit shift persists under this temperature correction. These
are descriptive comparisons. The intervention periods were already examined
in Phase 1, so a future confirmatory test would need independent data. Neither
phase estimates false-alarm rates or detection delay.

## Phase 3 · Mode 6 alert replay

With the archive at `data/trackedmodes.zip`, run these commands from the
repository root in Windows PowerShell with the project environment selected:

```powershell
$env:KW51_ARCHIVE = 'data/trackedmodes.zip'
python -m unittest discover -s tests -v
python kw51_phase2.py --archive $env:KW51_ARCHIVE
python kw51_phase3.py --archive $env:KW51_ARCHIVE
```

Phase 3 compares the matched linear model with the Phase 2 winner for Mode 6.
It uses only matched observations within the fitting range, with thresholds
calibrated separately for each model. The threshold is the 95th percentile of
absolute out-of-fold daily medians from the training period. Each full calendar
day ends at 23:00 archive time and requires at least six observations.
An alert starts after two consecutive daily medians exceed the threshold
in the same direction. A missing or below-threshold day breaks the run.
Alert state carries across period boundaries.

The reference run calibrated on 98 days per model. The thresholds were
0.014870 Hz for linear and 0.014961 Hz for piecewise. Both models produced
the same aggregate replay outcomes:

| Period | Evaluable days / full days | Alert starts | Alert-active days |
| --- | ---: | ---: | ---: |
| Pre-retrofit holdout | 45 / 45 | 0 | 0 |
| Retrofit | 106 / 136 | 8 | 60 |
| Post-retrofit | 108 / 110 | 1 | 107 |

The first alert started on 28 June 2019, 44 calendar days after the recorded
retrofit start. This is a retrospective, single-mode comparison on a campaign
already inspected in Phases 1 and 2. Timing is relative to the documented
intervention date. Detection delay from the actual shift onset and prospective
false-alarm performance remain unmeasured.

Outputs in `results/phase3` are `alert_summary.csv`, `daily_replay.csv`,
and `phase3_mode06.png`.

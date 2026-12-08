"""Compare pre-retrofit temperature models and reassess KW51 residual shifts."""
import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kw51 import MODES, POST, START, TEMPERATURE, load_kw51, split_periods

CANDIDATES = ("linear", "piecewise", "thermal_lag")
LAG_HOURS = 6


def validation_blocks(index):
    edges = [len(index) * percent // 100 for percent in (40, 55, 70, 85, 100)]
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        yield index[:start], index[start:end]


def design(rows, candidate, knot):
    temperature = rows[TEMPERATURE].to_numpy()
    columns = [np.ones(len(rows)), temperature]
    if candidate == "piecewise":
        columns.append(np.maximum(temperature - knot, 0))
    if candidate == "thermal_lag":
        columns.append(rows["lagged_temperature"].to_numpy())
    return np.column_stack(columns)


def fit(rows, mode, candidate):
    knot = rows[TEMPERATURE].median() if candidate == "piecewise" else np.nan
    matrix = design(rows, candidate, knot)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, rows[mode], rcond=None)
    if rank != matrix.shape[1] or len(rows) <= rank:
        raise ValueError(f"{mode}: insufficient independent observations for {candidate}")
    return knot, coefficients


def predict(rows, candidate, model):
    knot, coefficients = model
    return design(rows, candidate, knot) @ coefficients


def metrics(residual, temperature):
    correlation = np.nan
    if len(residual) > 2 and residual.nunique() > 1 and temperature.nunique() > 1:
        correlation = residual.corr(temperature)
    return dict(n=len(residual), rmse_hz=np.sqrt(residual.pow(2).mean()),
                mae_hz=residual.abs().mean(), median_residual_hz=residual.median(),
                residual_temperature_r=correlation)


def evaluate(frame, periods):
    training_index = periods.index[periods.eq("train")]
    folds = list(validation_blocks(training_index))
    scores, summaries, model_rows, evaluations, shifts = [], [], [], [], []
    mode06 = {}
    for mode in MODES:
        rows = frame[[TEMPERATURE, mode]].assign(
            lagged_temperature=frame[TEMPERATURE].shift(LAG_HOURS)
        ).dropna()
        fold_residuals = {candidate: [] for candidate in CANDIDATES}
        for fold, (fit_index, validation_index) in enumerate(folds, 1):
            training = rows.reindex(fit_index).dropna()
            validation = rows.reindex(validation_index).dropna()
            for candidate in CANDIDATES:
                model = fit(training, mode, candidate)
                residual = validation[mode] - predict(validation, candidate, model)
                fold_residuals[candidate].append(residual)
                scores.append(dict(mode=mode, fold=fold, candidate=candidate,
                                   n_train=len(training), n_validation_slots=len(validation_index),
                                   **metrics(residual, validation[TEMPERATURE])))

        pooled = {}
        for candidate, parts in fold_residuals.items():
            residual = pd.concat(parts)
            pooled[candidate] = metrics(residual, rows.loc[residual.index, TEMPERATURE])
        selected = min(CANDIDATES, key=lambda candidate: pooled[candidate]["rmse_hz"])
        summaries.extend(dict(mode=mode, candidate=candidate, selected=candidate == selected,
                              **pooled[candidate]) for candidate in CANDIDATES)

        training = rows.reindex(training_index).dropna()
        support_columns = [TEMPERATURE]
        if selected == "thermal_lag":
            support_columns.append("lagged_temperature")
        within = rows[support_columns].ge(training[support_columns].min()).all(axis=1)
        within &= rows[support_columns].le(training[support_columns].max()).all(axis=1)
        for candidate in dict.fromkeys(("linear", selected)):
            model = fit(training, mode, candidate)
            knot, coefficients = model
            model_rows.append(dict(mode=mode, candidate=candidate, selected=candidate == selected,
                                   n_train=len(training), knot_c=knot,
                                   intercept_hz=coefficients[0], temperature_coefficient=coefficients[1],
                                   extra_coefficient=coefficients[2] if len(coefficients) == 3 else np.nan,
                                   temp_min_c=training[TEMPERATURE].min(),
                                   temp_max_c=training[TEMPERATURE].max(),
                                   lag_temp_min_c=training["lagged_temperature"].min(),
                                   lag_temp_max_c=training["lagged_temperature"].max()))
            residual = rows[mode] - predict(rows, candidate, model)
            if mode == "mode_06":
                mode06[candidate] = residual.where(within)
            for support, eligible in (("all_matched", residual), ("within_range", residual[within])):
                medians = {}
                for period in ("pre_holdout", "retrofit", "post"):
                    sample = eligible[periods.loc[eligible.index].eq(period)]
                    summary = metrics(sample, rows.loc[sample.index, TEMPERATURE])
                    medians[period] = summary["median_residual_hz"]
                    evaluations.append(dict(mode=mode, candidate=candidate, support=support,
                                            period=period, n_hourly_slots=periods.eq(period).sum(),
                                            **summary))
                for period in ("retrofit", "post"):
                    shifts.append(dict(mode=mode, candidate=candidate, support=support, period=period,
                                       median_shift_hz=medians[period] - medians["pre_holdout"]))

    split_rows = [
        dict(fold=fold, fit_start=fit_index[0], fit_end=fit_index[-1],
             validation_start=valid[0], validation_end=valid[-1])
        for fold, (fit_index, valid) in enumerate(folds, 1)
    ]
    tables = dict(validation_splits=split_rows, validation_folds=scores, validation_models=summaries,
                  fitted_models=model_rows, evaluation=evaluations, median_shifts=shifts)
    return {name: pd.DataFrame(records) for name, records in tables.items()}, mode06


def plot_mode06(residuals, output):
    fig, axis = plt.subplots(figsize=(9, 3.8), layout="constrained")
    for label, series in residuals.items():
        daily = series.resample("1D", closed="right", label="right")
        median = daily.median().where(daily.count() >= 6).loc[:series.index.max()]
        axis.plot(median.index, median, label=label, linewidth=1)
    axis.axvspan(START, POST, color="#e5b661", alpha=0.25, label="Retrofit")
    axis.axhline(0, color="#555555", linewidth=0.7)
    locator = mdates.AutoDateLocator()
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.set(title="KW51 Mode 6 · Daily residuals within fitted temperature ranges",
             ylabel="Trailing daily median residual (Hz)")
    axis.legend(frameon=False)
    fig.savefig(output / "phase2_mode06.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", default=Path("results/phase2"), type=Path)
    args = parser.parse_args()
    frame = load_kw51(args.archive)
    periods = split_periods(frame.index)
    tables, mode06 = evaluate(frame, periods)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    plot_mode06(mode06, args.output)
    print(f"Compared {len(CANDIDATES)} temperature models across {len(MODES)} KW51 modes.")


if __name__ == "__main__":
    main()

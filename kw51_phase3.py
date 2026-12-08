"""Replay a fixed daily Mode 6 detector using matched Phase 2 temperature models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from kw51 import POST, START, TEMPERATURE, load_kw51, split_periods
from kw51_phase2 import LAG_HOURS, evaluate, fit, predict, validation_blocks

import matplotlib.pyplot as plt

MODE = "mode_06"
MIN_PAIRS = 6
QUANTILE = 0.95
PERSISTENCE = 2


def daily_residual(residual, index):
    hourly = residual.reindex(index)
    groups = hourly.resample("1D")
    count = groups.count()
    daily = pd.DataFrame({"n_pairs": count, "median_hz": groups.median()})
    daily["median_hz"] = daily.median_hz.where(
        (count >= MIN_PAIRS) & groups.size().eq(24)
    )
    daily.index += pd.Timedelta(hours=23)
    daily.index.name = "decision_time"
    return daily


def apply_detector(daily, threshold):
    result = daily.copy()
    # Missing and below-threshold days both break a run.
    directions = np.sign(result.median_hz.where(result.median_hz.abs() > threshold)).fillna(0)
    runs = directions.groupby(directions.ne(directions.shift()).cumsum()).cumcount() + 1
    result["alert_active"] = directions.ne(0) & runs.ge(PERSISTENCE)
    result["alert_start"] = directions.ne(0) & runs.eq(PERSISTENCE)
    return result


def compare(frame, periods):
    tables, _ = evaluate(frame, periods)
    winner = tables["validation_models"].query("mode == @MODE and selected").candidate.iloc[0]
    training_index = periods.index[periods.eq("train")]
    replay_index = periods.index[~periods.eq("train")]
    rows = frame[[TEMPERATURE, MODE]].assign(
        lagged_temperature=frame[TEMPERATURE].shift(LAG_HOURS)
    ).dropna()
    support = [TEMPERATURE, "lagged_temperature"] if winner == "thermal_lag" else [TEMPERATURE]

    def residual(candidate, train_index, score_index):
        train = rows.reindex(train_index).dropna()
        score = rows.reindex(score_index).dropna()
        within = score[support].ge(train[support].min()).all(axis=1)
        within &= score[support].le(train[support].max()).all(axis=1)
        score = score.loc[within]
        model = fit(train, MODE, candidate)
        return score[MODE] - predict(score, candidate, model)

    replays, summaries = {}, []
    for candidate in dict.fromkeys(("linear", winner)):
        calibration = pd.concat([
            daily_residual(residual(candidate, train, valid), valid).median_hz.dropna()
            for train, valid in validation_blocks(training_index)
        ])
        if calibration.empty:
            raise ValueError(f"No eligible calibration days for {candidate}")
        threshold = calibration.abs().quantile(QUANTILE)
        daily = daily_residual(residual(candidate, training_index, replay_index), replay_index)
        daily = daily.loc[daily.index <= replay_index[-1]]
        # Exclude the partial day at the start of the holdout from coverage.
        first_full_day = replay_index[0].ceil("D") + pd.Timedelta(hours=23)
        daily = apply_detector(daily.loc[first_full_day:], threshold)
        daily["period"] = periods.loc[daily.index]
        daily["threshold_hz"] = threshold
        replays[candidate] = daily

        for period, group in daily.groupby("period", sort=False):
            alerts = group.index[group.alert_start]
            first = alerts.min()
            summaries.append(dict(
                candidate=candidate, period=period, threshold_hz=threshold,
                calibration_days=len(calibration), full_days=len(group),
                evaluable_days=group.median_hz.count(), alert_starts=len(alerts),
                alert_active_days=group.alert_active.sum(), first_alert_start=first,
                days_from_retrofit_start=(first.normalize() - START).days
                if pd.notna(first) and period != "pre_holdout" else np.nan,
            ))
    return replays, pd.DataFrame(summaries)


def save_timeline(replays, output):
    fig, axes = plt.subplots(len(replays), 1, figsize=(10, 5), sharex=True,
                             squeeze=False, layout="constrained")
    for axis, (candidate, daily) in zip(axes[:, 0], replays.items(), strict=True):
        axis.plot(daily.index, daily.median_hz, color="#176b87", linewidth=1)
        threshold = daily.threshold_hz.iloc[0]
        axis.axhline(threshold, color="#555555", linestyle="--", label="Alert thresholds")
        axis.axhline(-threshold, color="#555555", linestyle="--")
        axis.axvspan(START, POST, color="#e5b661", alpha=0.25,
                     label="Retrofit")
        alerts = daily.loc[daily.alert_start, "median_hz"]
        axis.scatter(alerts.index, alerts, color="#a74426", s=18, label="Alert starts")
        axis.set_ylabel("Daily residual (Hz)")
        axis.set_title(candidate.replace("_", " ").capitalize(), loc="left")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("KW51 Mode 6 · Retrospective alert replay")
    fig.savefig(output / "phase3_mode06.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", default=Path("results/phase3"), type=Path)
    args = parser.parse_args()
    frame = load_kw51(args.archive)
    replays, summary = compare(frame, split_periods(frame.index))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(replays, names=["candidate"]).to_csv(args.output / "daily_replay.csv")
    summary.to_csv(args.output / "alert_summary.csv", index=False)
    save_timeline(replays, args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

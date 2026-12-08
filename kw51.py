"""Load and analyse the published KW51 tracked-mode archive."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat

ARCHIVE_MD5 = "5cdb446519d1150228fab51b3a002239"
START = pd.Timestamp("2019-05-15")
POST = pd.Timestamp("2019-09-28")
TEMPERATURE = "tBD31A"
CHANNELS = (
    "tBD31A", "rhBD31A", "tVL", "rhVL", "vpVL", "grVL",
    "drVL", "dnrVL", "raVL", "wsVL", "wdVL",
)
MODES = tuple(f"mode_{i:02}" for i in range(1, 15))


def load_kw51(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("Archive differs from Zenodo record 3745914.")
        stream.seek(0)
        with ZipFile(stream) as archive, archive.open("trackedmodes/trackedmodes.mat") as mat:
            modes = loadmat(mat, simplify_cells=True)["modes"]
    serial = modes["sdn"]
    frequency, environment = modes["f"], modes["env"]
    labels = tuple(modes["labels_env"])
    if (serial.shape != (11328,) or not np.isfinite(serial).all()
            or frequency.shape != (11328, 14)
            or environment.shape != (11328, 11) or labels != CHANNELS):
        raise ValueError("Unexpected KW51 tracked-mode schema.")
    # MATLAB datenum of 1970-01-01. Round away floating-point clock error.
    hours = (serial - 719529) * 24
    if not np.allclose(hours, np.rint(hours), atol=1e-6, rtol=0):
        raise ValueError("KW51 timestamps do not lie on an hourly grid.")
    index = pd.to_datetime(np.rint(hours).astype("int64"), unit="h")
    if not (index[1:] - index[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected strictly increasing and contiguous hourly timestamps.")
    index.name = "timestamp"
    frame = pd.DataFrame(np.column_stack([frequency, environment]), index=index,
                         columns=[*MODES, *labels])
    return frame.replace([np.inf, -np.inf], np.nan)


def split_periods(index):
    pre = index[index < START]
    cutoff = pre[int(len(pre) * 0.8)]
    return pd.Series(np.select([index < cutoff, index < START, index < POST],
                               ["train", "pre_holdout", "retrofit"], default="post"),
                     index=index, name="period")


def analyse(frame, periods):
    predictions, models, metrics = {}, [], []
    for mode in MODES:
        pairs = frame[[TEMPERATURE, mode]]
        train = pairs.loc[periods.eq("train")].dropna()
        x, y = train[TEMPERATURE], train[mode]
        if len(train) < 3 or x.nunique() < 2:
            models.append({"mode": mode, "n_train": len(train), "status": "insufficient data"})
            continue
        slope, intercept = np.polyfit(x, y, 1)
        low, high = x.min(), x.max()
        predicted = intercept + slope * pairs[TEMPERATURE]
        residual = pairs[mode] - predicted
        outside = pairs[TEMPERATURE].lt(low) | pairs[TEMPERATURE].gt(high)
        models.append(dict(mode=mode, n_train=len(train), status="fitted",
                           slope_hz_per_c=slope, intercept_hz=intercept,
                           train_mean_hz=y.mean(), train_temp_min_c=low, train_temp_max_c=high))
        predictions[mode] = pd.DataFrame({"observed_hz": pairs[mode],
                                          "predicted_hz": predicted, "residual_hz": residual})
        for period in periods.unique():
            for support in ("all", "within_train_range"):
                mask = periods.eq(period) & residual.notna()
                if support == "within_train_range":
                    mask &= ~outside
                r = residual[mask]
                temperature = pairs.loc[mask, TEMPERATURE]
                constant_residual = pairs.loc[mask, mode] - y.mean()
                correlation = np.nan
                if len(r) > 2 and r.nunique() > 1 and temperature.nunique() > 1:
                    correlation = r.corr(temperature)
                metrics.append(dict(
                    mode=mode, period=period, support=support, n=len(r),
                    n_extrapolated=int(outside[mask].sum()),
                    rmse_hz=np.sqrt(r.pow(2).mean()), mae_hz=r.abs().mean(),
                    mean_baseline_rmse_hz=np.sqrt(constant_residual.pow(2).mean()),
                    bias_hz=r.mean(), median_residual_hz=r.median(), residual_sd_hz=r.std(),
                    residual_temperature_r=correlation,
                ))
    return predictions, pd.DataFrame(models), pd.DataFrame(metrics)


def save_figures(frame, predictions, cutoff, output):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "figure.dpi": 120})

    def save(fig, axes, name):
        for ax in axes:
            ax.axvspan(START, POST, color="#e5b661", alpha=0.25, linewidth=0)
            ax.axvline(cutoff, color="#555555", linestyle="--", linewidth=0.8)
            ax.grid(axis="y", alpha=0.2)
        locator = mdates.AutoDateLocator()
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.supxlabel("Campaign time · dashed line = holdout start · shading = retrofit")
        fig.savefig(output / f"{name}.pdf")
        fig.savefig(output / f"{name}.png", dpi=300)
        plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, layout="constrained")
    for ax, columns, label in [
        (axes[0], ["tBD31A", "tVL"], "Temperature (°C)"),
        (axes[1], ["rhBD31A", "rhVL"], "Relative humidity (%)"),
    ]:
        for column, color in zip(columns, ["#176b87", "#a74426"], strict=True):
            ax.plot(frame.index, frame[column], linewidth=0.55, color=color, label=column)
        ax.set_ylabel(label)
        ax.legend(loc="upper left", frameon=False, ncol=2)
    save(fig, axes, "environment")

    for mode, series in predictions.items():
        fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, layout="constrained")
        axes[0].plot(series.index, series.predicted_hz, color="#a74426", lw=0.65, label="Predicted")
        axes[0].scatter(series.index, series.observed_hz, s=1.5, color="#176b87",
                        alpha=0.65, label="Observed")
        axes[0].legend(loc="upper left", frameon=False, ncol=2, markerscale=3)
        axes[0].set_ylabel("Frequency (Hz)")
        axes[1].scatter(series.index, series.residual_hz, s=1.5, color="#176b87", alpha=0.65)
        # Right-labelled bins only use observations at or before their plotted timestamp.
        daily = series.residual_hz.resample("1D", closed="right", label="right")
        median = daily.median().where(daily.count() >= 6).loc[:series.index.max()]
        axes[1].plot(median.index, median, color="#a74426", lw=1, label="Trailing 24 h median")
        axes[1].axhline(0, color="#333333", lw=0.65)
        axes[1].legend(loc="upper left", frameon=False)
        axes[1].set_ylabel("Residual (Hz)")
        fig.suptitle(f"KW51 · Mode {int(mode[-2:])} · Maes & Lombaert (2020)")
        save(fig, axes, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", default=Path("results"), type=Path)
    args = parser.parse_args()
    frame = load_kw51(args.archive)
    periods = split_periods(frame.index)
    predictions, models, metrics = analyse(frame, periods)
    args.output.mkdir(parents=True, exist_ok=True)
    split = periods.rename("period").reset_index().groupby("period", sort=False).timestamp
    split.agg(["min", "max", "size"]).to_csv(args.output / "splits.csv")
    availability = frame.notna().groupby(periods, sort=False).sum().T
    availability.to_csv(args.output / "available_counts.csv")
    missing = 1 - availability.div(periods.value_counts(sort=False), axis="columns")
    missing.to_csv(args.output / "missing_fraction.csv")
    models.to_csv(args.output / "models.csv", index=False)
    metrics.to_csv(args.output / "metrics.csv", index=False)
    save_figures(frame, predictions, periods[periods.eq("pre_holdout")].index[0], args.output)
    print(f"Analysed {len(frame):,} hourly slots and plotted {len(predictions)} modes.")


if __name__ == "__main__":
    main()

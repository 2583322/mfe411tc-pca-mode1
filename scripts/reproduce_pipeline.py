"""Rebuild the Tennessee Eastman Mode 1 PCA monitoring outputs.

Input auditing, model fitting, scoring, aggregation and report generation are
separate stages so each part can be reviewed and the Step 20 artifacts can be
regenerated from the source workbooks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_STEP20_DIR = ROOT / "results"
FAULT_PATTERN = re.compile(r"^mode1_(\d+)_(\d+)\.xlsx$", re.IGNORECASE)
FAULT_TYPES = range(1, 22)
RUNS_PER_TYPE = 10
DEFAULT_ONSET_HOURS = 8.0
EXPECTED_FAULTS = {
    (fault_type, run_id)
    for fault_type in FAULT_TYPES
    for run_id in range(1, RUNS_PER_TYPE + 1)
}


@dataclass
class PCAReference:
    """Hold the training-only scaler, PCA components and alarm limits."""

    features: list[str]
    scale_mean: pd.Series
    scale_std: pd.Series
    pca_center: np.ndarray
    components: np.ndarray
    latent_variance: np.ndarray
    t2_limit: float
    q_limit: float
    component_count: int


def make_logger(log_path: Path) -> Callable[[str], None]:
    """Write timestamped progress to the console and a run-specific log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} | {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    return log


def sha256_file(path: Path) -> str:
    """Calculate a file checksum in chunks to avoid loading the workbook at once."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_fault_file(path: Path) -> tuple[int, int] | None:
    """Read fault type and run ID from the workbook filename."""
    match = FAULT_PATTERN.fullmatch(path.name)
    return (int(match.group(1)), int(match.group(2))) if match else None


def validate_input_workbooks(
    raw_dir: Path, log: Callable[[str], None]
) -> tuple[Path, list[Path]]:
    """Check the normal workbook and the complete 21-by-10 fault matrix."""
    normal_path = raw_dir / "mode1_normal_50.xlsx"
    if not normal_path.is_file():
        raise FileNotFoundError(f"Missing normal workbook: {normal_path}")

    fault_paths = sorted(
        (path for path in raw_dir.glob("mode1_*_*.xlsx") if parse_fault_file(path)),
        key=lambda path: parse_fault_file(path) or (0, 0),
    )
    found = {parse_fault_file(path) for path in fault_paths}
    expected = {
        (fault_type, run_id)
        for fault_type in FAULT_TYPES
        for run_id in range(1, RUNS_PER_TYPE + 1)
    }
    missing = sorted(expected - found)
    unexpected = sorted(found - expected)
    if missing or unexpected:
        raise ValueError(
            f"Found {len(found)} fault workbooks; {len(missing)} are missing. "
            f"Missing examples: {missing[:8]}; unexpected examples: {unexpected[:8]}"
        )

    for number, path in enumerate([normal_path, *fault_paths], start=1):
        if not zipfile.is_zipfile(path) or path.stat().st_size <= 1000:
            raise ValueError(f"Workbook is not a readable XLSX package: {path}")
        if number % 20 == 0 or number == len(fault_paths) + 1:
            log(f"Input package audit {number}/{len(fault_paths) + 1}")
    log("Input audit passed: 1 normal workbook and 210 fault runs.")
    return normal_path, fault_paths


def numeric_features(frame: pd.DataFrame) -> list[str]:
    """Select numeric process variables while excluding time and label fields."""
    excluded = {
        "time", "timestamp", "sample", "sample_id", "index",
        "label", "fault", "class",
    }
    return [
        column for column in frame.select_dtypes(include="number").columns
        if str(column).strip().lower() not in excluded
    ]


def check_finite(frame: pd.DataFrame, source: str) -> None:
    """Stop when selected process variables contain missing or infinite values."""
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite process values found in {source}.")


def score_scaled(
    values: np.ndarray, reference: PCAReference
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate Hotelling T2, Q/SPE and reconstruction residuals."""
    scores = (values - reference.pca_center) @ reference.components.T
    reconstruction = scores @ reference.components + reference.pca_center
    residuals = values - reconstruction
    t2 = np.sum(scores**2 / reference.latent_variance, axis=1)
    q_spe = np.sum(residuals**2, axis=1)
    return t2, q_spe, residuals


def scale_features(frame: pd.DataFrame, reference: PCAReference) -> np.ndarray:
    """Apply the scaler learned from the normal training split."""
    selected = frame.loc[:, reference.features]
    check_finite(selected, "selected workbook features")
    return ((selected - reference.scale_mean) / reference.scale_std).to_numpy(float)


def fit_normal_reference(
    normal_path: Path, log: Callable[[str], None]
) -> tuple[PCAReference, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit training-only scaling/PCA, calibrate limits and score normal validation."""
    log(
        f"Environment: Python {sys.version.split()[0]}, "
        f"NumPy {np.__version__}, pandas {pd.__version__}"
    )
    log("Linear algebra preflight started (small SVD)")
    np.linalg.svd(np.eye(4))
    log("Linear algebra preflight passed")

    data = pd.read_excel(normal_path, sheet_name=0)
    features = numeric_features(data)
    if not features:
        raise ValueError(f"No numeric process variables found in {normal_path}.")
    process_data = data.loc[:, features]
    check_finite(process_data, str(normal_path))

    split = int(len(process_data) * 0.8)
    if split < 2 or split >= len(process_data):
        raise ValueError("Normal workbook is too short for an 80/20 chronological split.")
    training, validation = process_data.iloc[:split], process_data.iloc[split:]
    scale_mean = training.mean(axis=0)
    scale_std = training.std(axis=0, ddof=0).replace(0, 1)
    scaled_training = ((training - scale_mean) / scale_std).to_numpy(float)
    scaled_validation = ((validation - scale_mean) / scale_std).to_numpy(float)

    # Centre after scaling, then keep the smallest component count reaching 95%.
    pca_center = scaled_training.mean(axis=0)
    _, singular_values, right_vectors = np.linalg.svd(
        scaled_training - pca_center, full_matrices=False
    )
    variances = singular_values**2 / (len(training) - 1)
    if variances.sum() <= 0:
        raise ValueError("Normal training data have no measurable variance.")
    component_count = int(
        np.searchsorted(np.cumsum(variances / variances.sum()), 0.95) + 1
    )
    reference = PCAReference(
        features=features,
        scale_mean=scale_mean,
        scale_std=scale_std,
        pca_center=pca_center,
        components=right_vectors[:component_count],
        latent_variance=variances[:component_count],
        t2_limit=float("nan"),
        q_limit=float("nan"),
        component_count=component_count,
    )

    training_t2, training_q, _ = score_scaled(scaled_training, reference)
    reference.t2_limit = float(np.quantile(training_t2, 0.99))
    reference.q_limit = float(np.quantile(training_q, 0.99))
    validation_t2, validation_q, _ = score_scaled(scaled_validation, reference)
    validation_trace = pd.DataFrame(
        {
            "T2": validation_t2,
            "Q_SPE": validation_q,
            "T2_alarm": validation_t2 > reference.t2_limit,
            "Q_alarm": validation_q > reference.q_limit,
        },
        index=validation.index,
    )
    limits = {
        "method": "empirical training 99th percentile",
        "alpha": 0.99,
        "T2_limit": reference.t2_limit,
        "Q_SPE_limit": reference.q_limit,
        "n_components": component_count,
        "training_rows": len(training),
        "validation_rows": len(validation),
        "pca_fit_on": "scaled chronological training split only",
        "pca_solver": "numpy.linalg.svd(full_matrices=False)",
    }
    log(
        f"Reference fitted: {component_count} PCs; "
        f"T2={reference.t2_limit:.9f}; Q/SPE={reference.q_limit:.9f}."
    )
    return reference, validation, validation_trace, limits


def summarize_normal_validation(
    validation_trace: pd.DataFrame, reference: PCAReference
) -> pd.DataFrame:
    """Report empirical rates and contiguous alarm segments for normal data."""
    rows = []
    for metric, column, limit in (
        ("T2", "T2_alarm", reference.t2_limit),
        ("Q/SPE", "Q_alarm", reference.q_limit),
    ):
        positions = np.flatnonzero(validation_trace[column].to_numpy())
        segments = (
            np.split(positions, np.where(np.diff(positions) > 1)[0] + 1)
            if len(positions)
            else []
        )
        rows.append(
            {
                "metric": metric,
                "control_limit": limit,
                "validation_samples": len(validation_trace),
                "alarm_samples": int(validation_trace[column].sum()),
                "normal_validation_alarm_rate": float(validation_trace[column].mean()),
                "alarm_segments": len(segments),
                "longest_alarm_segment": max((len(item) for item in segments), default=0),
            }
        )
    return pd.DataFrame(rows)

def normalized_header(value: object) -> str:
    """Normalize headers to match common workbook time-column variants."""
    return re.sub(r"\s+", "", str(value)).casefold()


def xmv_id(value: object) -> int | None:
    """Extract an XMV process-variable number from a column name."""
    match = re.fullmatch(r"\s*xmv\s*[-_ ]?(\d+)\s*", str(value), re.IGNORECASE)
    return int(match.group(1)) if match else None


def align_fault_features(
    data: pd.DataFrame, reference: PCAReference, path: Path
) -> pd.DataFrame:
    """Order each run's process variables to match the normal model by XMV ID."""
    feature_ids = [xmv_id(column) for column in reference.features]
    if any(identifier is None for identifier in feature_ids):
        raise ValueError(f"Normal feature names are not XMV-labelled in {path.name}.")
    run_columns = {
        xmv_id(column): column
        for column in data.columns
        if xmv_id(column) is not None
    }
    if set(feature_ids) != set(run_columns) or len(feature_ids) != len(run_columns):
        raise ValueError(f"Variables in {path.name} do not match the normal workbook.")

    aligned = data[[run_columns[identifier] for identifier in feature_ids]].copy()
    aligned.columns = reference.features
    check_finite(aligned, path.name)
    return aligned


def find_time_column(data: pd.DataFrame, path: Path) -> object:
    """Locate the time column even when spaces or unit formatting differ."""
    for column in data.columns:
        if normalized_header(column) in {"time(h)", "timeh", "time"}:
            return column
    raise ValueError(f"No time column found in {path.name}.")


def score_one_fault(
    path: Path, reference: PCAReference, onset_hours: float
) -> tuple[dict[str, object], dict[str, object], list[dict[str, object]]]:
    """Return alarm, delay and residual-contribution records for one run."""
    parsed = parse_fault_file(path)
    if parsed is None:
        raise ValueError(f"Unexpected fault workbook name: {path.name}")
    fault_type, run_id = parsed

    data = pd.read_excel(path, sheet_name=0)
    time_column = find_time_column(data, path)
    aligned = align_fault_features(data, reference, path)
    t2, q_spe, residuals = score_scaled(scale_features(aligned, reference), reference)
    t2_alarm = t2 > reference.t2_limit
    q_alarm = q_spe > reference.q_limit
    either_alarm = t2_alarm | q_alarm

    run_record = {
        "fault_type": fault_type,
        "run_id": run_id,
        "file": path.name,
        "samples": len(data),
        "T2_alarm_samples": int(t2_alarm.sum()),
        "T2_alarm_rate": float(t2_alarm.mean()),
        "Q_alarm_samples": int(q_alarm.sum()),
        "Q_alarm_rate": float(q_alarm.mean()),
        "either_alarm_samples": int(either_alarm.sum()),
        "either_alarm_rate": float(either_alarm.mean()),
        "T2_limit": reference.t2_limit,
        "Q_SPE_limit": reference.q_limit,
    }

    hours = pd.to_numeric(data[time_column], errors="coerce").to_numpy(float)
    if not np.isfinite(hours).all():
        raise ValueError(f"Non-finite time values found in {path.name}.")
    post = hours >= onset_hours
    pre = hours < onset_hours
    post_positions = np.flatnonzero(post)
    first = (
        int(post_positions[np.flatnonzero(either_alarm[post])[0]])
        if either_alarm[post].any()
        else None
    )
    sustained = next(
        (
            int(position)
            for position in post_positions
            if position + 2 < len(either_alarm)
            and post[position : position + 3].all()
            and either_alarm[position : position + 3].all()
        ),
        None,
    )
    first_hours = float(hours[first]) if first is not None else np.nan
    sustained_hours = float(hours[sustained]) if sustained is not None else np.nan

    delay_record = {
        "fault_type": fault_type,
        "run": run_id,
        "file": path.name,
        "samples": len(data),
        "pre_onset_alarm_rate": float(either_alarm[pre].mean()) if pre.any() else np.nan,
        "post_onset_T2_alarm_rate": float(t2_alarm[post].mean()) if post.any() else np.nan,
        "post_onset_Q_alarm_rate": float(q_alarm[post].mean()) if post.any() else np.nan,
        "post_onset_either_alarm_rate": float(either_alarm[post].mean()) if post.any() else np.nan,
        "first_alarm_hours": first_hours,
        "first_alarm_delay_minutes": (
            max(0.0, (first_hours - onset_hours) * 60)
            if np.isfinite(first_hours) else np.nan
        ),
        "first_3_consecutive_alarm_hours": sustained_hours,
        "sustained_alarm_delay_minutes": (
            max(0.0, (sustained_hours - onset_hours) * 60)
            if np.isfinite(sustained_hours) else np.nan
        ),
    }

    contributions = []
    if post.any():
        mean_squared_residual = np.mean(residuals[post] ** 2, axis=0)
        contributions = [
            {
                "fault_type": fault_type,
                "feature": feature,
                "mean_squared_residual": float(value),
            }
            for feature, value in zip(reference.features, mean_squared_residual)
        ]
    return run_record, delay_record, contributions


def score_fault_runs(
    paths: list[Path],
    reference: PCAReference,
    onset_hours: float,
    log: Callable[[str], None],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score every fault run without refitting the normal reference model."""
    runs, delays, contributions = [], [], []
    for index, path in enumerate(paths, start=1):
        run, delay, variable_contributions = score_one_fault(
            path, reference, onset_hours
        )
        runs.append(run)
        delays.append(delay)
        contributions.extend(variable_contributions)
        if index % 20 == 0 or index == len(paths):
            log(f"Fault scoring {index}/{len(paths)} ({path.name})")

    run_table = pd.DataFrame(runs).sort_values(
        ["fault_type", "run_id"]
    ).reset_index(drop=True)
    delay_table = pd.DataFrame(delays).sort_values(
        ["fault_type", "run"]
    ).reset_index(drop=True)
    contribution_table = pd.DataFrame(
        contributions,
        columns=["fault_type", "feature", "mean_squared_residual"],
    )
    return run_table, delay_table, contribution_table


def summarize_fault_results(
    runs: pd.DataFrame, delays: pd.DataFrame, contributions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate alarm rates, detection delays and top residual contributors."""
    by_type = (
        runs.groupby("fault_type", sort=True)
        .agg(
            runs=("file", "count"),
            total_samples=("samples", "sum"),
            mean_run_T2_alarm_rate=("T2_alarm_rate", "mean"),
            median_run_T2_alarm_rate=("T2_alarm_rate", "median"),
            mean_run_Q_alarm_rate=("Q_alarm_rate", "mean"),
            median_run_Q_alarm_rate=("Q_alarm_rate", "median"),
            mean_run_either_alarm_rate=("either_alarm_rate", "mean"),
            median_run_either_alarm_rate=("either_alarm_rate", "median"),
            T2_alarm_samples=("T2_alarm_samples", "sum"),
            Q_alarm_samples=("Q_alarm_samples", "sum"),
            either_alarm_samples=("either_alarm_samples", "sum"),
        )
        .reset_index()
    )
    for metric, samples in (
        ("T2", "T2_alarm_samples"),
        ("Q", "Q_alarm_samples"),
        ("either", "either_alarm_samples"),
    ):
        by_type[f"pooled_{metric}_alarm_rate"] = by_type[samples] / by_type["total_samples"]

    delay_by_type = (
        delays.groupby("fault_type", sort=True)
        .agg(
            runs=("run", "count"),
            median_first_alarm_delay_min=("first_alarm_delay_minutes", "median"),
            median_sustained_delay_min=("sustained_alarm_delay_minutes", "median"),
            no_alarm_runs=("first_alarm_delay_minutes", lambda values: int(values.isna().sum())),
            mean_pre_onset_alarm_rate=("pre_onset_alarm_rate", "mean"),
            mean_post_onset_alarm_rate=("post_onset_either_alarm_rate", "mean"),
        )
        .reset_index()
    )
    if contributions.empty:
        top_contributions = contributions.copy()
    else:
        top_contributions = (
            contributions.sort_values(
                ["fault_type", "mean_squared_residual"],
                ascending=[True, False],
            )
            .groupby("fault_type", as_index=False, sort=True)
            .head(5)
            .reset_index(drop=True)
        )
    return by_type, delay_by_type, top_contributions


def build_step20_tables(
    runs: pd.DataFrame,
    by_type: pd.DataFrame,
    delay_by_type: pd.DataFrame,
    normal: pd.DataFrame,
    onset_hours: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the per-fault and overall tables used by the Step 20 report."""
    per_type = by_type.merge(
        delay_by_type[
            [
                "fault_type",
                "median_first_alarm_delay_min",
                "median_sustained_delay_min",
                "no_alarm_runs",
                "mean_pre_onset_alarm_rate",
            ]
        ],
        on="fault_type",
        how="left",
        validate="one_to_one",
    )
    per_type = per_type[
        [
            "fault_type", "runs", "total_samples",
            "mean_run_T2_alarm_rate", "mean_run_Q_alarm_rate",
            "mean_run_either_alarm_rate", "median_first_alarm_delay_min",
            "median_sustained_delay_min", "no_alarm_runs",
            "mean_pre_onset_alarm_rate",
        ]
    ]
    normal_rates = normal.set_index("metric")["normal_validation_alarm_rate"]
    pooled_rate = runs["either_alarm_samples"].sum() / runs["samples"].sum()
    overall = pd.DataFrame(
        [
            ("fault_runs_scored", float(len(runs)), "runs"),
            ("fault_types_scored", float(runs["fault_type"].nunique()), "types"),
            ("runs_per_fault_type", float(runs.groupby("fault_type").size().median()), "runs"),
            ("macro_mean_combined_alarm_rate", float(per_type["mean_run_either_alarm_rate"].mean()), "fraction; mean of fault-type mean run rates"),
            ("pooled_combined_alarm_rate", float(pooled_rate), "fraction; pooled alarm samples / pooled samples"),
            ("median_of_fault_type_median_sustained_delay", float(per_type["median_sustained_delay_min"].median()), "minutes; sustained means 3 consecutive alarms"),
            ("normal_validation_T2_alarm_rate", float(normal_rates["T2"]), "fraction"),
            ("normal_validation_Q_SPE_alarm_rate", float(normal_rates["Q/SPE"]), "fraction"),
            ("assumed_fault_onset", float(onset_hours), "hours; scenario-specific onset was not independently verified"),
        ],
        columns=["metric", "value", "definition"],
    )
    return per_type, overall

def format_ranked_rates(table: pd.DataFrame, column: str, low: bool) -> str:
    """Format the three highest or lowest combined alarm fractions."""
    ranked = table.sort_values(column, ascending=low, kind="stable").head(3)
    return ", ".join(
        f"{int(row.fault_type)} ({row[column]:.1%})"
        for _, row in ranked.iterrows()
    )


def format_ranked_delays(table: pd.DataFrame, column: str, low: bool) -> str:
    """Format the three fastest or slowest median sustained delays."""
    ranked = (
        table.dropna(subset=[column])
        .sort_values(column, ascending=low, kind="stable")
        .head(3)
    )
    return ", ".join(
        f"{int(row.fault_type)}: {row[column]:.1f}"
        for _, row in ranked.iterrows()
    )


def build_step20_summary(
    runs: pd.DataFrame,
    per_type: pd.DataFrame,
    overall: pd.DataFrame,
    normal: pd.DataFrame,
    onset_hours: float,
) -> str:
    """Generate the Markdown interpretation from the current run's tables."""
    values = overall.set_index("metric")["value"]
    normal_rows = normal.set_index("metric")
    t2 = normal_rows.loc["T2"]
    q_spe = normal_rows.loc["Q/SPE"]
    run_count = len(runs)
    fault_count = int(runs["fault_type"].nunique())
    runs_per_type = int(runs.groupby("fault_type").size().median())
    macro_rate = values["macro_mean_combined_alarm_rate"]
    pooled_rate = values["pooled_combined_alarm_rate"]
    median_delay = values["median_of_fault_type_median_sustained_delay"]
    validation_samples = int(t2["validation_samples"])
    t2_rate = t2["normal_validation_alarm_rate"]
    t2_alarms = int(t2["alarm_samples"])
    q_rate = q_spe["normal_validation_alarm_rate"]
    q_alarms = int(q_spe["alarm_samples"])

    return f"""# Step 20 — Final results summary

## Scope and evidence

The PCA monitoring pipeline scored {run_count} fault runs across {fault_count} fault types, with {runs_per_type} runs per type. The combined T2-or-Q/SPE alarm fraction averaged {macro_rate:.1%} across fault types; the sample-pooled fraction was {pooled_rate:.1%}. These are alarm fractions, not classification accuracy, because the workbook rows do not provide row-level fault/no-fault labels.

On the {validation_samples}-sample normal validation segment, the observed T2 alarm fraction was {t2_rate:.1%} ({t2_alarms} samples) and Q/SPE was {q_rate:.1%} ({q_alarms} samples). Treat these as empirical validation false-alarm rates for this split, not guaranteed future rates.

## Detection timing

The median across fault types of their run-median sustained detection delay was {median_delay:.1f} minutes, where a sustained alarm means three consecutive flagged samples. The calculation assumes fault onset at {onset_hours:.1f} h. This onset convention is not independently confirmed by project-local scenario documentation, so delays must be presented as conditional estimates until verified.

Highest combined alarm fractions: {format_ranked_rates(per_type, "mean_run_either_alarm_rate", False)}.

Lowest combined alarm fractions: {format_ranked_rates(per_type, "mean_run_either_alarm_rate", True)}.

Fastest median sustained delays (fault type: minutes): {format_ranked_delays(per_type, "median_sustained_delay_min", True)}.

Slowest median sustained delays (fault type: minutes): {format_ranked_delays(per_type, "median_sustained_delay_min", False)}.

## Interpretation and limits

Detection performance varies substantially by fault type. A high alarm fraction indicates that this normal-trained PCA model frequently flags samples from that fault run; it does not establish fault-classification accuracy or operational usefulness by itself. Review per-run variation, pre-onset alarms and sensor residual contributions before recommending deployment. Thresholds were estimated from normal training data, and this analysis uses a chronological normal-data split. No deployment, safety or economic benefit is established by these results alone.

## Reproduction

Run python scripts/reproduce_pipeline.py --output-dir results/reproducibility/run1 from the repository root. The command writes run audit files and regenerates the Step 20 tables and figures in results/tables/ and results/figures/. Use the --step20-dir option to select another report-output root.
"""


def write_step20_figures(
    per_type: pd.DataFrame,
    runs: pd.DataFrame,
    delays: pd.DataFrame,
    figure_dir: Path,
) -> None:
    """Create the Step 20 alarm and detection-delay plots with run variation."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    fault_types = per_type["fault_type"].astype(int).to_numpy()
    positions = np.arange(len(fault_types))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )

    # Alarm bars use means of run-level fractions; error bars are one SD.
    alarm_values = per_type["mean_run_either_alarm_rate"].to_numpy()
    alarm_sd = (
        runs.groupby("fault_type")["either_alarm_rate"]
        .std()
        .reindex(fault_types)
        .fillna(0)
        .to_numpy()
    )
    high = set(per_type.nlargest(3, "mean_run_either_alarm_rate")["fault_type"].astype(int))
    low = set(per_type.nsmallest(3, "mean_run_either_alarm_rate")["fault_type"].astype(int))
    colors = [
        "#18334F" if fault_type in high else
        "#E08A35" if fault_type in low else
        "#2F9488"
        for fault_type in fault_types
    ]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.bar(
        positions, alarm_values, color=colors, yerr=alarm_sd, capsize=2,
        error_kw={"ecolor": "#32475B", "elinewidth": 1},
    )
    ax.set_title("Combined T2 or Q/SPE alarm fraction by fault type", loc="left")
    ax.set_xlabel("Fault type")
    ax.set_ylabel("Mean run-level alarm fraction")
    ax.set_xticks(positions, fault_types)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.text(0.10, 0.02, "Bars: mean of run-level fractions. Error bars: ±1 SD across runs.",
             fontsize=9, color="#53677A")
    fig.tight_layout(rect=(0.03, 0.06, 0.99, 0.98))
    fig.savefig(figure_dir / "mode1_step20_alarm_rates_by_fault_type.png",
                dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Delay bars use type medians; error bars show the run-level interquartile range.
    medians = per_type["median_sustained_delay_min"].to_numpy(dtype=float)
    groups = delays.groupby("fault_type")["sustained_alarm_delay_minutes"]
    lower, upper = [], []
    for fault_type, median in zip(fault_types, medians):
        values = groups.get_group(fault_type).dropna()
        if values.empty or not np.isfinite(median):
            lower.append(0.0)
            upper.append(0.0)
        else:
            lower.append(max(0.0, median - float(values.quantile(0.25))))
            upper.append(max(0.0, float(values.quantile(0.75)) - median))
    valid = per_type.dropna(subset=["median_sustained_delay_min"])
    fastest = set(valid.nsmallest(1, "median_sustained_delay_min")["fault_type"].astype(int))
    slowest = set(valid.nlargest(1, "median_sustained_delay_min")["fault_type"].astype(int))
    colors = [
        "#18334F" if fault_type in fastest else
        "#E08A35" if fault_type in slowest else
        "#2F9488"
        for fault_type in fault_types
    ]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.bar(
        positions, medians, color=colors, yerr=np.array([lower, upper]), capsize=2,
        error_kw={"ecolor": "#32475B", "elinewidth": 1},
    )
    ax.set_title("Sustained detection delay by fault type", loc="left")
    ax.set_xlabel("Fault type")
    ax.set_ylabel("Median delay (minutes)")
    ax.set_xticks(positions, fault_types)
    finite = medians[np.isfinite(medians)]
    upper_limit = float(finite.max() * 1.18) if len(finite) else 1.0
    ax.set_ylim(0, max(upper_limit, 1.0))
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    fig.text(0.10, 0.02, "Bars: per-type medians. Error bars: run-level interquartile range.",
             fontsize=9, color="#53677A")
    fig.tight_layout(rect=(0.03, 0.06, 0.99, 0.98))
    fig.savefig(figure_dir / "mode1_step20_detection_delays_by_fault_type.png",
                dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    output_dir: Path,
    step20_dir: Path,
    runs: pd.DataFrame,
    by_type: pd.DataFrame,
    delays: pd.DataFrame,
    delay_by_type: pd.DataFrame,
    contributions: pd.DataFrame,
    top_contributions: pd.DataFrame,
    normal: pd.DataFrame,
    validation_trace: pd.DataFrame,
    limits: dict[str, object],
    manifest: dict[str, object],
    onset_hours: float,
) -> None:
    """Write audit files plus report-ready Step 20 tables and figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_tables = {
        "mode1_fault_run_detection_summary.csv": runs,
        "mode1_fault_type_detection_summary.csv": by_type,
        "mode1_fault_detection_delay_by_run.csv": delays,
        "mode1_fault_detection_delay_by_type.csv": delay_by_type,
        "mode1_fault_qspe_variable_contributions.csv": contributions,
        "mode1_fault_qspe_top5_variables_by_type.csv": top_contributions,
        "mode1_normal_50_normal_validation_summary.csv": normal,
    }
    for filename, table in audit_tables.items():
        table.to_csv(output_dir / filename, index=False)
    validation_trace.to_csv(
        output_dir / "mode1_normal_50_validation_monitoring.csv",
        index_label="sample_index",
    )
    (output_dir / "mode1_normal_50_monitoring_limits.json").write_text(
        json.dumps(limits, indent=2), encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    per_type, overall = build_step20_tables(
        runs, by_type, delay_by_type, normal, onset_hours
    )
    tables_dir = step20_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    per_type.to_csv(tables_dir / "mode1_step20_by_fault_type.csv", index=False)
    overall.to_csv(tables_dir / "mode1_step20_overall_summary.csv", index=False)
    summary = build_step20_summary(runs, per_type, overall, normal, onset_hours)
    (tables_dir / "mode1_step20_final_summary.md").write_text(
        summary, encoding="utf-8"
    )
    write_step20_figures(per_type, runs, delays, step20_dir / "figures")


def build_manifest(
    normal_path: Path,
    fault_paths: list[Path],
    reference: PCAReference,
    onset_hours: float,
) -> dict[str, object]:
    """Record source checksums, software versions and model settings."""
    return {
        "normal_file_sha256": sha256_file(normal_path),
        "faults": [
            {"name": path.name, "bytes": path.stat().st_size,
             "sha256": sha256_file(path)}
            for path in fault_paths
        ],
        "fault_count": len(fault_paths),
        "fault_types": len(FAULT_TYPES),
        "runs_per_type": RUNS_PER_TYPE,
        "python": sys.version,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "pca_solver": "numpy.linalg.svd(full_matrices=False)",
        "pca_components": reference.component_count,
        "T2_limit": reference.t2_limit,
        "Q_SPE_limit": reference.q_limit,
        "onset_assumption_hours": onset_hours,
    }


def run_pipeline(
    raw_dir: Path, output_dir: Path, step20_dir: Path, onset_hours: float
) -> None:
    """Coordinate each stage without embedding the analysis in main()."""
    log = make_logger(output_dir.resolve() / "progress.log")
    normal_path, fault_paths = validate_input_workbooks(raw_dir.resolve(), log)
    reference, _, validation_trace, limits = fit_normal_reference(normal_path, log)
    normal = summarize_normal_validation(validation_trace, reference)
    runs, delays, contributions = score_fault_runs(
        fault_paths, reference, onset_hours, log
    )
    by_type, delay_by_type, top_contributions = summarize_fault_results(
        runs, delays, contributions
    )
    manifest = build_manifest(normal_path, fault_paths, reference, onset_hours)
    write_outputs(
        output_dir.resolve(),
        step20_dir.resolve(),
        runs,
        by_type,
        delays,
        delay_by_type,
        contributions,
        top_contributions,
        normal,
        validation_trace,
        limits,
        manifest,
        onset_hours,
    )
    log(
        f"COMPLETE: {len(runs)} runs, {runs['fault_type'].nunique()} fault types, "
        f"{reference.component_count} PCs. Step 20 outputs written to "
        f"{step20_dir.resolve()}."
    )


def main() -> None:
    """Read command-line paths and start the end-to-end reproduction."""
    parser = argparse.ArgumentParser(
        description="Reproduce the PCA analysis and Step 20 outputs."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--step20-dir", type=Path, default=DEFAULT_STEP20_DIR)
    parser.add_argument(
        "--onset-hours", type=float, default=DEFAULT_ONSET_HOURS,
        help="Assumed fault onset in hours; default is 8.0.",
    )
    args = parser.parse_args()
    run_pipeline(args.raw_dir, args.output_dir, args.step20_dir, args.onset_hours)


if __name__ == "__main__":
    main()



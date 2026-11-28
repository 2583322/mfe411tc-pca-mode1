# Tennessee Eastman PCA Fault Monitoring

This project fits a PCA reference model from normal-operation Tennessee Eastman Process (TEP) Mode 1 data and evaluates Hotelling's T² and Q/SPE monitoring on 21 fault types, with 10 runs per type.

## Reproduce the analysis

The public repository's executable entry point is `scripts/reproduce_pipeline.py`. It documents the main program and its analysis stages in English docstrings and comments. It performs the following steps:

1. Checks that the expected 210 fault workbooks are present and readable.
2. Splits normal data chronologically (first 80% for training, final 20% for validation), fits scaling on training data only, and retains enough PCA components to explain at least 95% of training variance.
3. Sets T² and Q/SPE control limits to the empirical 99th percentile of training statistics.
4. Scores normal validation and all fault runs without refitting the model, calculates detection delays and Q/SPE variable contributions, then writes audit tables and an input SHA-256 manifest.
5. Regenerates the Step 20 per-fault and overall tables, Markdown summary, and two figures from those same run-level results.

The source workbooks are not included. Obtain the permitted Mode 1 files separately and place them directly in `data/raw/` using these names:

```text
data/raw/mode1_normal_50.xlsx
data/raw/mode1_1_1.xlsx ... data/raw/mode1_21_10.xlsx
```

Use Python 3.12 and the pinned dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-repro.txt
python scripts/reproduce_pipeline.py --output-dir results/reproducibility/run1
python scripts/reproduce_pipeline.py --output-dir results/reproducibility/run2
```

Compare the seven aggregate CSV files in `run1` and `run2`, and compare their `manifest.json` input checksums. The recorded verification in `results/tables/reproducibility_check.md` reports that both independent runs scored all 210 workbooks, selected 35 PCs, produced identical input manifests and matching aggregate tables (comparison tolerance: `rtol=1e-8`, `atol=1e-11`).

Each command also regenerates the report-ready Step 20 files in `results/tables/` and `results/figures/`. Pass `--step20-dir <path>` to write those files under another output root.

## Environment note

For reproduction, create a fresh Python environment and install the pinned dependencies listed above. During local testing, the pre-existing `mfe411` Conda environment terminated during a NumPy linear-algebra operation. The successful verification environment and package versions are recorded in `results/tables/reproducibility_check.md`.

## Results

- `results/tables/mode1_step20_overall_summary.csv` and `mode1_step20_by_fault_type.csv` contain Step 20 summary tables.
- `results/tables/mode1_step20_final_summary.md` is a report-ready summary.
- `results/figures/` contains the Step 20 alarm-rate and detection-delay figures.
- Local runs write manifests, progress logs, and detailed tables under `results/reproducibility/`; these run folders are excluded from version control. The compact comparison report is kept in `results/tables/`.

## Interpretation notes

- Detection-delay calculations use a fault onset assumption of 8.0 h and define sustained detection as three consecutive alarm samples. Confirm the onset convention against the selected scenario documentation before treating delays as ground truth.
- Alarm fractions are monitoring rates, not classification accuracy; row-level fault/no-fault labels are unavailable.

## Data-use and repository scope

The raw workbooks, processed row-level tables, fitted model files, and notebooks with embedded workbook outputs are intentionally excluded from this repository. Keep source data local and follow the coursework scenario-pack terms. The self-contained reproduction script and aggregated, report-ready outputs are provided so a reviewer can inspect the method without receiving restricted records.


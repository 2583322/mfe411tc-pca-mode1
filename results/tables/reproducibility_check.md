# Reproducibility verification

- Two independent runs scored 210 files, 21 fault types, 10 runs each.
- Input SHA-256 manifests identical: **True**.
- Both fits selected 35 PCs and produced T²=54.558154116363, Q/SPE=6.265201960601.
- Two-run table comparison (rtol=1e-8, atol=1e-11): **True**.

| CSV output | Run 1 vs Run 2 | New run vs prior saved output |
|---|---|---|
| `mode1_fault_run_detection_summary.csv` | True (rows=210; max_abs=0 ()) | True (rows=210; max_abs=1.42e-14 (T2_limit)) |
| `mode1_fault_type_detection_summary.csv` | True (rows=21; max_abs=0 ()) | True (rows=21; max_abs=2.22e-16 (mean_run_T2_alarm_rate)) |
| `mode1_fault_detection_delay_by_run.csv` | True (rows=210; max_abs=0 ()) | True (rows=210; max_abs=0 ()) |
| `mode1_fault_detection_delay_by_type.csv` | True (rows=21; max_abs=0 ()) | True (rows=21; max_abs=4.44e-16 (mean_post_onset_alarm_rate)) |
| `mode1_fault_qspe_variable_contributions.csv` | True (rows=8610; max_abs=0 ()) | True (rows=8610; max_abs=4.91e-11 (mean_squared_residual)) |
| `mode1_fault_qspe_top5_variables_by_type.csv` | True (rows=105; max_abs=0 ()) | True (rows=105; max_abs=4.91e-11 (mean_squared_residual)) |
| `mode1_normal_50_normal_validation_summary.csv` | True (rows=2; max_abs=0 ()) | True (rows=2; max_abs=1.42e-14 (control_limit)) |

Environment: Python 3.12.14, NumPy 2.3.5, pandas 3.0.1.
Detection-delay onset remains the 8.0 h assumption.

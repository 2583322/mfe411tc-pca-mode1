# Step 20 — Final results summary

## Scope and evidence

The PCA monitoring pipeline scored 210 fault runs across 21 fault types, with 10 runs per type. The combined T²-or-Q/SPE alarm fraction averaged 48.7% across fault types; the sample-pooled fraction was 48.7%. These are alarm fractions, not classification accuracy, because the workbook rows do not provide row-level fault/no-fault labels.

On the 601-sample normal validation segment, the observed T² alarm fraction was 7.5% (45 samples) and Q/SPE was 3.0% (18 samples). Treat these as empirical validation false-alarm rates for this split, not guaranteed future rates.

## Detection timing

The median across fault types of their run-median sustained detection delay was 124.0 minutes, where a sustained alarm means three consecutive flagged samples. The calculation assumes fault onset at 8.0 h. This onset convention is not independently confirmed by project-local scenario documentation, so delays must be presented as conditional estimates until verified.

Highest combined alarm fractions: 14 (81.7%), 2 (81.2%), 1 (81.2%).

Lowest combined alarm fractions: 21 (9.3%), 15 (9.8%), 16 (9.8%).

Fastest median sustained delays (fault type: minutes): 19: 35.0, 14: 43.5, 6: 61.0.

Slowest median sustained delays (fault type: minutes): 16: 200.0, 10: 167.0, 13: 165.0.

## Interpretation and limits

Detection performance varies substantially by fault type. A high alarm fraction indicates that this normal-trained PCA model frequently flags samples from that fault run; it does not establish fault-classification accuracy or operational usefulness by itself. Review per-run variation, pre-onset alarms and sensor residual contributions before recommending deployment. Thresholds were estimated from normal training data, and this analysis uses a chronological normal-data split. No deployment, safety or economic benefit is established by these results alone.

## Reproduction

Run the preceding notebook cells to regenerate the Step 15 to 19 CSVs, then run Step 20. Outputs are the overall and per-type CSVs in `results/tables/`, this summary, and the two Step 16/17 figures copied into `results/figures/`.

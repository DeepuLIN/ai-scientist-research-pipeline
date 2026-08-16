# Historical Airfoil tensor-spline study

This directory preserves a sanitized historical study recovered from ignored
local artifacts under
`results/airfoil_noise/20260816_155021_tensor_spline_angle_interpolation`.
The aggregate numbers here match the saved JSON outputs and manuscript. No
experiment was rerun, no dataset was loaded, and no metrics were recalculated
during recovery.

These results are not protocol-certified and must not be described as globally
leakage-safe, untouched, independent final evidence. An earlier exploratory
study repeatedly accessed the same deterministic held-out test split. The
later study preserved here separated its own development runs from its final
run, but that does not restore the global novelty of the already observed test
split.

`final_experiment_snapshot.py` is a byte-for-byte historical copy of the later
study's `run_5.py`. It is evidence, not the active Airfoil template. It retains
obsolete behavior, including a public `--final-eval` option and an in-run final
marker, and must not be executed as the current protocol implementation.

No durable `FINAL_EVALUATION_STATE.json` has been created retroactively. Such
a state would fabricate provenance that did not exist when the recovered run
was performed. A future confirmatory evaluation requires a newly preregistered
protocol and genuinely unobserved data.

The preserved JSON is aggregate-only. Row-level labels, predictions, residuals,
test indices, conformal interval endpoints, logs, plots exposing individual
observations, the old final marker, and the PDF are intentionally excluded.

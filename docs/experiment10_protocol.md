# Experiment 10: validation-only ensembles and test-time views

Status: completed on the frozen validation split. No Experiment 10 training or test evaluation was performed; see the [scientific report](../reports/experiments/experiment10/SCIENTIFIC_REPORT.md). The repeatedly inspected validation split is not an independent external holdout; the historical test split has already been examined and is excluded.

## Design

Use the six Experiment 9B quality-augmented, validation-macro-F1-selected checkpoints: baseline and SRF for each seed 42, 43 and 44. Evaluate all six individually, then equal-weight probability averages of the three baselines, the three SRFs and all six models. For **every** individual and ensemble, compare identity, four quarter-turn rotations and all eight square dihedral transformations (four rotations of the original plus four rotations after a horizontal reflection). This is 9 model/group definitions × 3 view settings = 27 validation results; no model or view setting is selected using test data.

The existing clean evaluation transform resizes to 224×224, converts to tensor and applies ImageNet normalization. Views are exact `rot90`/horizontal `flip` operations applied afterward, with no additional interpolation. For each image, average softmax probability vectors equally across views; for ensembles, average the per-model probabilities equally. Do not average logits. The same fixed validation image IDs and order are used for every pass.

## Integrity, outputs and timing

Preflight verifies the frozen split SHA-256, cache metadata and headers, six checkpoint hashes against the saved 9B factorial records, strict architecture/weights and class ordering through the restricted checkpoint loader, augmentation/seed/normalization metadata, and the selected epoch against each training summary. The validation IDs are explicitly selected; no test indices are used. Models load sequentially, one at a time. The script stops on inconsistent labels, order, probabilities or incomplete coverage.

The runner refuses to overwrite an existing `reports/experiments/experiment10/` directory. An interrupted run leaves its new directory and logs for inspection; remove nothing automatically. A successful run writes full-precision JSON with validation IDs, labels, ten-class probabilities, predictions, metrics, per-class reports, confusion matrices, checkpoint provenance, constituent comparisons and view-versus-identity comparisons, plus corresponding CSVs. Prediction coverage is the fraction of validation images with a prediction: no abstention or confidence threshold is applied.

Each individual/view combination is timed as a separate measured pass, including batch preparation and GPU work but excluding model loading, which is recorded separately. Ensemble inference time is **composed**, not separately benchmarked: sum the measured standalone sequential member-pass times for the same view setting and add measured CPU probability-fusion time. Shared cached predictions are used for analysis; the composed number estimates a sequential ensemble execution and should not be interpreted as a separately observed wall time or parallel latency. Inference times can vary with cache, GPU contention and power state.

## Execution

Inspect the plan and verify checkpoints without inference:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_experiment10.ps1 -PlanOnly
```

For a later independent execution, omit `-PlanOnly`. Logs are written under Git-ignored `data/cache/verification/experiment10_runs/`. The runner uses the frozen validation split only and does not train or download weights.

The 18 individual/view passes process 6 × (1+4+8) × 1,774 = 138,372 image-views, plus model loading and ensemble fusion. At roughly 300–500 image-views/s this suggests 5–8 minutes of idealized forward-pass time; allow **10–25 minutes** including data loading, checkpoint verification, serialization and contention. This is an estimate, not a measurement. Full probability outputs may occupy approximately **10–25 MB**; reserve additional space for logs and filesystem overhead. Running all view options on repeatedly inspected validation data is exploratory and does not establish statistical significance, calibrated confidence or external-survey generalization.

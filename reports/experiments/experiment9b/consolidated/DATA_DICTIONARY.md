# Experiment 9B numerical data dictionary

The original per-epoch and per-evaluation JSON files are authoritative. These CSVs are indexes created without rounding source numeric values. Empty fields mean not recorded or not applicable, never zero. All classification and corruption results use the frozen 1,774-image validation split; no test images are included. Three seeds are not independent datasets and sample SD is descriptive, not a significance test. Run `python scripts/consolidate_experiment9b.py` only when `consolidated/` does not already exist: it refuses to overwrite output.

Common fields: `seed` is the integer training seed; `model` is `baseline` or `spatial_region`; `augmentation` is `on` or `off`; `split` is `validation`; `epoch` is the completed training epoch; `source_file` is a repository-relative authoritative JSON path. `scope` distinguishes `epoch_validation`, `robustness` and `generalization`. `condition` identifies clean, a corruption, JPEG or gamma; `severity` is 0 for clean, 1–3 for the original corruptions, JPEG quality 20 or gamma exponent 0.6 for generalization. Metrics called accuracy, precision, recall or F1 are proportions, not percentages.

## Existing production exports

`../epoch_metrics.csv`: one row per completed epoch. Besides common fields: `train_loss`, `val_loss` are mean cross-entropy; `accuracy`, `macro_f1`, `weighted_f1` are validation proportions; `train_seconds`, `val_seconds` are measured loop seconds; `train_images_per_second`, `val_images_per_second` are processed images divided by loop seconds; `peak_allocated_bytes`, `peak_reserved_bytes` are CUDA peak byte counts; `peak_process_working_set_bytes` is the main process peak working-set bytes, **not** total system or worker memory; `checkpoint` is its path, `sha256` its recorded digest, `checkpoint_bytes` its size, and `selected` whether selected by validation macro F1. Epoch numbers are one-based.

`../robustness_metrics.csv`: common fields plus `condition`, `severity`, validation `accuracy` and `macro_f1`. It has 13 conditions per selected checkpoint. Class reports and matrices are indexed below; the original evaluation seed is 2026 plus the sample index as implemented in the evaluation script.

`../factorial_results.json`: authoritative saved configuration-level results, per-seed values, means, sample SD, effects and criteria. `mean_corrupted_macro_f1` weights each of the 12 non-clean corruption/severity conditions equally. The other saved metrics are `clean_accuracy`, `clean_macro_f1`, `clean_weighted_f1`, `jpeg_macro_f1`, and `gamma_macro_f1`.

## Consolidated exports

`selected_checkpoint_metrics.csv`: common fields plus `selected_epoch`, `completed_epochs`, validation `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `mean_corrupted_macro_f1`; `checkpoint`, `checkpoint_sha256`, `parameter_count` and `source_file` identify the selected model and original epoch record.

`per_class_metrics.csv`: common scope/condition/epoch fields plus `class_or_average` (canonical class name, `macro avg` or `weighted avg` where available), `precision`, `recall`, `f1`, `support` (number of true validation examples). Original robustness JSON contains class rows only; epoch and generalization reports also contain averages. Epoch clean reports and separately run clean robustness reports are distinct source records and are intentionally both indexed.

`confusion_matrices.csv`: common scope fields plus `true_class_id`, `true_class`, `predicted_class_id`, `predicted_class`, `count`. Counts are validation examples at the matrix row (true) and column (predicted). Ten-by-ten matrices are stored as 100 long-form rows each.

`prediction_distributions.csv`: common scope fields plus `class_id`, `class_name`, `predicted_count`, `total_count`, `derivation`. Predicted counts are derived as confusion-matrix column sums, not separately recorded per-image predictions.

`generalization_metrics.csv`: common fields plus `condition`, `parameter` (JPEG quality or gamma exponent), `n_samples`, validation `accuracy`, `macro_f1` and `source_file`. These are held-out synthetic operators on the same validation images, not external validation.

`multiseed_statistics.csv`: `metric`, `model`, `augmentation`, `seed`, `value`, `mean`, `sample_stddev`, `n_seeds`, `source_file`. Mean and sample SD are copied at full available precision from factorial JSON; SD uses denominator n−1 and `n_seeds` is 3. Mean and SD repeat on the three seed rows.

`factorial_effects.csv`: `metric`, `effect`, `seed`, `difference`, `mean_difference`, `sample_stddev`, `n_seeds`, `source_file`. Effects are signed differences in proportions. `baseline_augmentation` and `srf_augmentation` mean on minus off within architecture; `unaugmented_architecture` and `augmented_architecture` mean SRF minus baseline within augmentation level. `augmentation` and `architecture` are the corresponding main effects averaged over the other factor; `interaction` is `(SRF on − SRF off) − (baseline on − baseline off)`.

`execution_timeline.csv`: common identity fields plus `completed_epochs`, `selected_epoch`, `stale_epochs_at_end` (consecutive epochs without strict macro-F1 improvement), `patience_epochs`, `max_epochs`, `stop_condition_derived` (`patience`, `epoch_budget`, or `patience_and_budget`); `training_seconds` and `validation_seconds` are sums of recorded epoch-loop times. `wall_start`, `wall_end` are blank because per-run wall timestamps were not recorded. `summary_file` points to the original history.

`run_index.csv`: common identity fields plus `config_path`, `config_sha256`, `checkpoint`, `checkpoint_sha256`, `architecture`, `selected_epoch`, `parameter_count`. Configuration SHA-256 is computed from the unmodified source file, not a hash of an inferred configuration.

`production_timeline.json`: `source_log`, `start_local`, `end_local`, `timezone`, `wall_seconds`, `start_and_end_precision`, `per_run_wall_timestamps`, and `note`. Timestamps come from the production PowerShell log, which has one-second resolution and no recorded UTC offset; the time-zone label is the user's environment. The raw log remains Git-ignored and was included in the separate backup.

`environment.json`: `source_config` and `source_log` identify the original run configuration and log; `python`, `torch`, `torchvision` are recorded version strings and `gpu_from_log` is the GPU name printed by preflight. `dataset_sha256_recorded` and `split_sha256_recorded` come from `source_dataset_hash`; `operating_system` is attributed to the user environment, since the per-run configuration did not record it. `per_run_configurations` points to the configuration index. The `note` identifies unrecorded production telemetry; no live environment query is attributed to the completed run.

`generation_verification.json`: counts of source records checked, output table rows and recorded limitations. An independent audit is separately recorded where available. No production GPU utilization, temperature, total system RAM, paging or disk measurements were recorded; do not substitute feasibility measurements as production telemetry.

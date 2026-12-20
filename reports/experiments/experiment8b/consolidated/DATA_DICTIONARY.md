# Data dictionary

Original JSON reports remain authoritative; no values were rounded for these machine-readable exports. Empty cells mean missing or not applicable, never zero. All timestamps are local time without an offset in the source. CSV values use decimal source representations; matrices and distributions identify whether values are source counts or derived column sums.

`clean_macro_f1` is validation macro F1 under the clean condition. `mean_corrupted_macro_f1` is the equally weighted arithmetic mean of macro F1 across the 12 non-clean corruption conditions. Paired differences subtract the right-hand model from the left-hand model for the same seed. Sample standard deviation uses n-1. These are proportions; multiply by 100 for percentage points. Feature-zeroing is an intervention that can introduce distribution shift and does not establish causality.

## all_epoch_metrics.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `architecture` | checkpoint architecture identifier |
| `epoch` | one-based completed epoch |
| `train_loss` | mean training cross-entropy loss |
| `validation_loss` | mean validation cross-entropy loss |
| `validation_accuracy` | validation accuracy as a proportion |
| `macro_f1` | unweighted mean class F1, proportion |
| `weighted_f1` | support-weighted class F1, proportion |
| `train_seconds` | training loop duration in seconds |
| `validation_seconds` | validation loop duration in seconds |
| `train_images_per_second` | training samples divided by training loop seconds |
| `validation_images_per_second` | validation samples divided by validation loop seconds |
| `peak_allocated_bytes` | peak allocated CUDA memory in bytes |
| `peak_reserved_bytes` | peak reserved CUDA memory in bytes |
| `peak_process_working_set_bytes` | peak process working set in bytes |
| `optimizer` | optimizer name from configuration |
| `learning_rate` | configured learning rate |
| `weight_decay` | configured optimizer weight decay |
| `batch_size` | training batch size |
| `early_stopping_patience_epochs` | configured patience in epochs |
| `planned_epochs` | maximum configured epochs |
| `completed_epochs` | number of recorded epochs |
| `stop_reason_derived` | derived from completed epochs vs configured budget; see limitations |
| `selection_metric` | checkpoint selection rule |
| `is_selected` | whether epoch is the selected checkpoint |
| `parameter_count` | trainable parameter count |
| `checkpoint_path` | repository-relative checkpoint path |
| `checkpoint_size_bytes` | actual checkpoint size in bytes |
| `checkpoint_sha256` | SHA-256 of actual checkpoint, checked against epoch JSON |
| `source_epoch_json` | authoritative per-epoch JSON path |

## selected_checkpoint_metrics.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `architecture` | checkpoint architecture identifier |
| `epoch` | one-based completed epoch |
| `train_loss` | mean training cross-entropy loss |
| `validation_loss` | mean validation cross-entropy loss |
| `validation_accuracy` | validation accuracy as a proportion |
| `macro_f1` | unweighted mean class F1, proportion |
| `weighted_f1` | support-weighted class F1, proportion |
| `train_seconds` | training loop duration in seconds |
| `validation_seconds` | validation loop duration in seconds |
| `train_images_per_second` | training samples divided by training loop seconds |
| `validation_images_per_second` | validation samples divided by validation loop seconds |
| `peak_allocated_bytes` | peak allocated CUDA memory in bytes |
| `peak_reserved_bytes` | peak reserved CUDA memory in bytes |
| `peak_process_working_set_bytes` | peak process working set in bytes |
| `optimizer` | optimizer name from configuration |
| `learning_rate` | configured learning rate |
| `weight_decay` | configured optimizer weight decay |
| `batch_size` | training batch size |
| `early_stopping_patience_epochs` | configured patience in epochs |
| `planned_epochs` | maximum configured epochs |
| `completed_epochs` | number of recorded epochs |
| `stop_reason_derived` | derived from completed epochs vs configured budget; see limitations |
| `selection_metric` | checkpoint selection rule |
| `is_selected` | whether epoch is the selected checkpoint |
| `parameter_count` | trainable parameter count |
| `checkpoint_path` | repository-relative checkpoint path |
| `checkpoint_size_bytes` | actual checkpoint size in bytes |
| `checkpoint_sha256` | SHA-256 of actual checkpoint, checked against epoch JSON |
| `source_epoch_json` | authoritative per-epoch JSON path |

## per_class_metrics.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `scope` | epoch_validation, robustness, or ablation |
| `condition` | corruption or region-zeroing condition |
| `severity` | corruption severity, clean is 0; empty for other scopes |
| `epoch` | one-based completed epoch |
| `source_file` | repository-relative source record path |
| `class_or_average` | original class name, macro avg, or weighted avg |
| `precision` | class precision as a proportion |
| `recall` | class recall as a proportion |
| `f1` | class F1 as a proportion |
| `support` | number of true examples |

## confusion_matrices.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `scope` | epoch_validation, robustness, or ablation |
| `condition` | corruption or region-zeroing condition |
| `severity` | corruption severity, clean is 0; empty for other scopes |
| `epoch` | one-based completed epoch |
| `source_file` | repository-relative source record path |
| `matrix_kind` | row/column meaning of the saved count matrix |
| `row_class_id` | row class index 0–9 |
| `row_class` | row class name |
| `column_class_id` | column class index 0–9 |
| `column_class` | column class name |
| `count` | number of examples in matrix cell |

## robustness_metrics.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `condition` | corruption or region-zeroing condition |
| `severity` | corruption severity, clean is 0; empty for other scopes |
| `n_samples` | number of validation samples |
| `accuracy` | accuracy as a proportion |
| `macro_f1` | unweighted mean class F1, proportion |
| `corruption_seed` | base corruption seed; dataset index added by evaluator |
| `checkpoint_path` | repository-relative checkpoint path |
| `source_file` | repository-relative source record path |

## regional_ablation_metrics.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `region_zeroed` | zeroed spatial feature group |
| `accuracy` | accuracy as a proportion |
| `macro_f1` | unweighted mean class F1, proportion |
| `weighted_f1` | support-weighted class F1, proportion |
| `prediction_changes` | count of changed predictions after feature zeroing |
| `accuracy_change` | ablated minus clean accuracy, proportion |
| `macro_f1_change` | ablated minus clean macro F1, proportion |
| `inference_seconds` | ablated inference duration in seconds if recorded |
| `inference_images_per_second` | ablated inference throughput if recorded |
| `peak_allocated_bytes` | peak allocated CUDA memory in bytes |
| `peak_reserved_bytes` | peak reserved CUDA memory in bytes |
| `source_file` | repository-relative source record path |

## computational_efficiency.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `epoch` | one-based completed epoch |
| `train_seconds` | training loop duration in seconds |
| `validation_seconds` | validation loop duration in seconds |
| `train_images_per_second` | training samples divided by training loop seconds |
| `validation_images_per_second` | validation samples divided by validation loop seconds |
| `peak_allocated_bytes` | peak allocated CUDA memory in bytes |
| `peak_reserved_bytes` | peak reserved CUDA memory in bytes |
| `peak_process_working_set_bytes` | peak process working set in bytes |
| `parameter_count` | trainable parameter count |
| `source_epoch_json` | authoritative per-epoch JSON path |

## prediction_distributions.csv

| Column | Meaning / unit |
|---|---|
| `experiment` | experiment8 for seed 42; experiment8b for seeds 43 and 44 |
| `seed` | training random seed; frozen split is unchanged |
| `model` | baseline, global_control, or spatial_region |
| `scope` | epoch_validation, robustness, or ablation |
| `condition` | corruption or region-zeroing condition |
| `severity` | corruption severity, clean is 0; empty for other scopes |
| `epoch` | one-based completed epoch |
| `source_file` | repository-relative source record path |
| `class_id` | class index 0–9 |
| `class_name` | class name |
| `predicted_count` | number predicted as this class |
| `total_count` | number of examples |
| `derivation` | method used to derive this distribution |

## multiseed_statistics.csv

| Column | Meaning / unit |
|---|---|
| `model` | baseline, global_control, or spatial_region |
| `metric` | name of primary comparison metric |
| `seed` | training random seed; frozen split is unchanged |
| `value` | unrounded source numeric value |
| `mean` | mean across the three seeds |
| `sample_stddev` | sample standard deviation across three seeds (n-1 denominator) |
| `source_file` | repository-relative source record path |

## paired_comparisons.csv

| Column | Meaning / unit |
|---|---|
| `comparison` | left_minus_right paired model name |
| `metric` | name of primary comparison metric |
| `seed` | training random seed; frozen split is unchanged |
| `difference` | left model minus right model for the same seed |
| `mean_difference` | mean of same-seed paired differences |
| `sample_stddev` | sample standard deviation across three seeds (n-1 denominator) |
| `source_file` | repository-relative source record path |

## all_numeric_values.csv

| Column | Meaning / unit |
|---|---|
| `source_file` | repository-relative source record path |
| `json_pointer` | RFC 6901 pointer to a numeric source value |
| `value` | unrounded source numeric value |

## execution_logs.csv

| Column | Meaning / unit |
|---|---|
| `log_group` | source execution-log directory |
| `source_file` | repository-relative source record path |
| `size_bytes` | source file size in bytes |
| `sha256` | SHA-256 of source log |
| `first_timestamp_local` | first recorded timestamp in user local time; offset not recorded |
| `terminal_timestamp_local` | last timestamp only if explicit completion/stop is present |
| `observed_duration_seconds` | difference between first and terminal timestamps, seconds |
| `terminal_event_observed` | whether an explicit terminal message was found |

## log_lines.csv

| Column | Meaning / unit |
|---|---|
| `source_file` | repository-relative source record path |
| `line_number` | one-based original log line number |
| `raw_line` | full unmodified decoded line of the original log |

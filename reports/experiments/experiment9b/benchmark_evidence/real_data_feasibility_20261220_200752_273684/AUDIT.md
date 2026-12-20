# Short real-cache feasibility audit

The authoritative raw JSON and Windows counter CSV files are in `raw/`; their byte-for-byte verified copies and post-run source snapshots are listed in `preservation_manifest.json`. Snapshots document files observed after execution, not independent proof of their contents at every instant during the run. No test images were used.

The current `scripts/experiment9b_data.py` and `scripts/experiment9b_train.py` were amended after these snapshots were made: the former now uses the explicit-index cache reader and the latter selects four workers. Their current hashes therefore differ from the preserved snapshots by design. All preserved destination files and the unchanged raw source records have been independently hash-verified against the manifest.

Each cell used seed 42, pretrained baseline or SRF, the historical quality transform with deterministic 9B per-sample seeds, batch size 32, AdamW, full precision and persistent workers. The script measured first-batch worker startup, trained on four warmup batches, synchronized, then timed 24 batches (768 images). The timer ends after retrieving the float64 weighted loss on the GPU; GPU events bracket transfer/forward/backward/optimizer work, while data wait and GPU work can overlap. The two/four-worker mean losses match exactly for each architecture. Matching two scalar means is not proof that every image, gradient or later trajectory is identical.

| Architecture | Workers | Images/s | Mean loss | First-batch startup (s) | Peak system used (GiB) | Peak summed working sets (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 2 | 356.74878113127505 | 1.632174327969551 | 6.391373099999328 | 10.060909271240234 | 2.793781280517578 |
| baseline | 4 | 488.78210074849466 | 1.632174327969551 | 12.660641300000862 | 11.148372650146484 | 4.158023834228516 |
| SRF | 2 | 472.3537442430007 | 1.7767518411080043 | 6.319846899998083 | 9.982646942138672 | 3.088024139404297 |
| SRF | 4 | 476.5314171635229 | 1.7767518411080043 | 12.315781599998445 | 10.829219818115234 | 4.261253356933594 |

All four counter processes exited successfully. For baseline four-worker, the 30 available-memory samples had a minimum of 4,249 MiB; page-input rate median was 5.838699503642424 pages/s, mean 354.5942669709303 and maximum 7595.96229052303. For SRF four-worker, minimum available memory was 4,532 MiB, with median 8.79207704907415, mean 17.53111368214469 and maximum 122.92193637560574 pages/s. Baseline four-worker disk-read rate median/max were 20,723.77017030868 / 31,107,980.36522149 bytes/s; SRF four-worker were 57,435.69333748884 / 500,990.78983002435 bytes/s. Page inputs include reads of file-backed pages and do not alone identify pagefile thrashing. The counters are system-wide; 30-second captures include startup and idle, and the training phase has no absolute timestamp markers. Short spikes cannot be reliably attributed to the timed batches.

No sustained low-memory condition is visible in these short system-wide captures, but the baseline spike is real evidence of page input, not proof that four workers are pressure-free. Four workers add approximately 1.2–1.4 GiB to the sampled sum of process working sets versus two; shared pages may be counted multiple times. The 24-batch timed window lasts only about 1.6–2.2 seconds and benefits from prefetch and cache warmth. It cannot establish full-epoch throughput, sustained paging, thermals, or long-run stability. Run and review the separately prepared 512-batch-per-architecture test before production.

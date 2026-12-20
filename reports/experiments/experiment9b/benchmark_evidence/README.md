# Experiment 9 synthetic benchmark evidence

These scripts and JSON files were copied byte-for-byte from the system temporary directory and verified by SHA-256 against the originals. The two JSON files preserve the available raw floating-point measurements. The original loader-only and seeding probe scripts did not persist their stdout; their earlier reported numbers are not invented here.

The benchmark used synthetic repeated 256×256 RGB images, random-initialized ten-class GalaxyLens models, batch size 32, full precision and AdamW; it did not measure real cache access, a full epoch or a controlled dedicated machine. Startup and concurrent applications influence sampled system CPU/GPU readings. The long runs measured two repetitions of 64 batches after warmup; pinned-memory and synchronization probes were shorter. Sampled process working sets may double-count shared memory. The separate seed probe compared 12 synthetic examples; it does not establish whole-training equivalence. The CPU-only probe avoids reseeding CUDA while applying per-sample seeds.

These scripts are preserved evidence, not the production training pipeline. Running them may overwrite their original temporary result paths; copy or adapt them before rerunning if those temporary files must be retained.

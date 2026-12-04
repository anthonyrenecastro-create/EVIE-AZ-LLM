# Vectorized Attractor — EVIE research track

Pinned conventional baseline: `0f75bd5c72e311d44cbade38066660ad20c5de65`, branch `baseline/evie-2p5b-locked`. The baseline files are unchanged. This pin is not server-enforced branch protection.

Install: extract `EVIE_AZ-LLM_Coherence_Alpha_002.zip`, then extract the combined `EVIE_T3n_Attractor_Optimized_Overlay.zip` into the root containing `models/`. Alternatively, extract the earlier T3n compatibility overlay and copy the four Python files in this branch to their matching paths. The GitHub research branch is an additive patch; the original model and vendored field code are in those separately supplied archives. No license inferred. Use `FastT3nAZTransformer` in `research/t3n_evie/optimized.py` with `FieldOptions(attractor=.05)`. The `FastGeometricAttractorAttention` subclass also preserves original parameter names. Both original reference classes remain untouched. Original adapter CPU/scale guard retained.

Run `python -m pytest -q tests experiments/t3n_evie/test_adapter.py experiments/t3n_evie/test_attractor_fast.py` and `python -m experiments.t3n_evie.benchmark_attractor_fast`.

The vectorized chain Laplacian preserves visible-prefix ordering and degree normalization, and applies the original field-9 bounded Euler update. Query tiling avoids materializing a full attention score matrix, but autograd can retain intermediate tensors across tiles. No fused CUDA implementation claimed. Nonzero dropout masks may differ across tilings; parity tests use no dropout. Numerical differences from reduction ordering are expected.

CPU results: 69 passed, 2 skipped; 41.82x forward and 39.16x forward+backward speedup at 256 positions versus original field graph loops. Target shape [1,24,1024,128] produced finite no-gradient output, tile64/tile128 difference <=2.09e-7. See the JSON reports. These are attention-only CPU results, not full-model training speed or quality improvements. No GPU measurement, 2.5B allocation, or training. Next gate: CUDA parity, actual peak VRAM, matched small-model learning experiments, then separately reviewed 2.5B experimental runner. No changes to baseline runner.

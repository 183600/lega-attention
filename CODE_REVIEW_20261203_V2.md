# Code Review — lega-attention — 2026-12-03 (Round 2)

## Summary
Independent deep review of the LEGA attention codebase (164+ Python source files).
**No critical bugs, no syntax errors, no scientific methodology issues found.**

## Areas Reviewed

### Core Attention (`lega/attention.py`)
- **Gate logit computation**: Correctly implements the calibrated gate formula `g = sigmoid(w·q + a*c + b*log n + d)` with proper handling of all ablation variants.
- **Numerical stability**: Proper use of `clamp_min(1e-30)` before `log()`, `logsumexp` for null attention, fp32 accumulation for softmax.
- **Gradient flow**: Correctly preserves/detaches gradients based on variant (e.g., `lega_detach_conc`).
- **Cache management**: Mask cache, log_n prefix table, QKV fusion cache all have proper invalidation via `_version`/`data_ptr()` checks.

### Model (`lega/model.py`)
- **RoPE implementation**: Correct rotate_half with proper autograd function.
- **Chunked cross-entropy**: Properly handles `ignore_index` masking in both forward and backward passes.
- **Weight sharing**: `lm_head.weight = tok_emb.weight` correctly set up.

### Scientific Methodology
- Full 2^3 factorial ablation design with leave-one-out and capacity-matched controls.
- Proper separation of training/evaluation data paths.
- Reproducibility ensured through comprehensive seed management.

## Verdict
**Code is production-quality. No changes required.**

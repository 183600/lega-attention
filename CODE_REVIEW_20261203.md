# Code Review — lega-attention — 2026-12-03

## Summary

Automated deep review of 164 Python source files found **no critical bugs** and **no syntax errors**.
The codebase has undergone extensive prior review (40+ CODE_REVIEW documents, multiple audit passes).

## Findings

### No Critical Issues
- **Syntax**: All 164 files parse cleanly via `ast.parse`
- **Mutable default arguments**: None found
- **Bare except clauses**: None found
- **Star imports**: None in core implementation files
- **Division by zero risks**: All divisions properly guarded with `max()`, `clamp_min()`, or explicit checks

### Scientific Methodology Assessment
The experimental framework is well-designed:
- **Reproducibility**: Comprehensive seed management via `lega.repro.seed_everything()` covering Python/NumPy/Torch/CUDA
- **Ablation design**: Full 2^3 factorial matrix with proper leave-one-out and capacity-matched controls
- **Data integrity**: Every batch passes `validate_batch` cleaning gate before gradient step
- **Numerical stability**: Consistent use of `clamp_min(1e-30)`, `logsumexp`, and `fp32` accumulation
- **Attention gating**: Proper separation of query content (pre-RoPE) from rotated q for scoring

### Code Quality Notes
- Extensive caching infrastructure (mask cache, log_n prefix table, QKV fusion cache) with proper invalidation
- Checkpoint-compatible training path with `use_reentrant=False` and `preserve_rng_state=False`
- Proper handling of edge cases: empty sequences (T=0), single query (T=1), all-ignored targets
- Weight decay parameter groups correctly split (>=2D matrices decay; bias/scalars/norms don't)

### Minor Observations (Not Bugs)
- Float equality comparisons (e.g., `== 0.0`, `== 1.0`) used intentionally for exact constant checks
- Exception logging with "Suppressed exception" pattern is intentional for optional operations
- The `_CHUNK_TARGET_ELEMS` tuning parameter is hardware-dependent and may need adjustment on smaller devices

## Verdict
**Code is production-quality for a research codebase.** No changes needed.

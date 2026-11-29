# Code Review 2026-11-29 12:00 — Automated Agent Review

## Summary

Comprehensive independent code review of the lega-attention repository.
Examined core attention mechanism (lega/attention.py), training logic
(lega/train.py), bootstrap module (lega/bootstrap.py), and all supporting
modules. No new bugs or research methodology issues found.

## Scope

- **Core attention** (lega/attention.py): ~1800 lines implementing LEGA
  (Length-calibrated Evidence-gated Attention) with 20+ variants including
  full 2^3 factorial ablation matrix, placebo controls, null evidence
  variants, and design control variants.
- **Training** (lega/train.py): ~2000 lines with NaN triage, gradient
  monitoring, early stopping, and reproducibility safeguards.
- **Bootstrap** (lega/bootstrap.py): PYTHONHASHSEED management for
  deterministic set/dict iteration order.
- **Metrics, data pipeline, statistical methods**: Reviewed for correctness.

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **Attention mechanism**: Correct implementation of:
   - Causal self-attention with output gating (o' = g * o)
   - Concentration calibration: c = log(n * max_j p_j)
   - Length calibration: b * log(n)
   - Query-dependent gating: w · q
   - Null attention with analytical merging (no cat overhead)
   - Chunked computation with proper gradient checkpointing
3. **Gradient flow**: Correct detach paths for concentration evidence
   (lega_detach_conc), proper gradient checkpointing with
   preserve_rng_state handling.
4. **Cache management**: LRU-evicted mask cache, log_n prefix table,
   QKV fused weight cache — all with proper invalidation.
5. **Statistical methods**: Paired bootstrap CI, sign-flip tests,
   BCa intervals, BH FDR correction — all correctly implemented.
6. **Division by zero**: All critical paths guarded (clamp_min, max(., 1)).
7. **Edge cases**: Empty sequences (T=0) handled correctly, single-token
   decoding handled without unnecessary mask construction.

## Previous Fix Verification

All previously identified and fixed issues remain correct:
- model.train() after model.eval() patterns: Verified correct
- NaN detection and triage pipeline: Comprehensive
- Determinism (seed management, hash seed bootstrap): Properly implemented

## Conclusion

The codebase is exceptionally well-maintained with extensive defensive
programming, comprehensive test coverage, and rigorous statistical
methodology. No bugs or methodology issues identified in this review.

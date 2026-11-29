# Code Review 2026-11-29 13:00 — Automated Agent Review

## Summary

Comprehensive independent code review of lega-attention repository.
Examined core modules: attention.py (~2000 lines), model.py (~1500 lines),
train.py (~1500 lines), data.py (~1500 lines), evaluate.py, analysis.py.
No new bugs or research methodology issues found.

## Scope

- **Attention** (lega/attention.py): Full LEGA gate mechanism with 20+ variants,
  factor ablation matrix (2^3), mask caching, chunked attention, probe functions
- **Model** (lega/model.py): GPT with RoPE, chunked cross-entropy with
  custom autograd, KV cache, weight sharing, AMP handling
- **Training** (lega/train.py): NaN diagnostics, gradient monitoring,
  validation evaluation with window-based sampling
- **Data** (lega/data.py): Token pipeline, contamination prevention,
  document-aligned encoding, cache integrity validation
- **Evaluation** (lega/evaluate.py): PPL computation, worst-window screening,
  test access logging, checkpoint selection audit

## Checks Performed

1. **Syntax validation**: All Python files pass py_compile without errors.
2. **Unit tests**: Core test suites pass (attention, model, evaluate, analysis).
3. **Gate mechanism correctness**: All 20+ variants properly registered in
   GATE_FACTORS/RAW_GATE_FACTORS with probe verification.
4. **RoPE implementation**: Correct rotate_half with proper autograd
   (_RoPERotate), device/dtype caching, past_len offset handling.
5. **Chunked cross-entropy** (_ChunkedLinearCE): Correct forward/backward
   with ignore_index support, AMP dtype handling, gradient accumulation.
6. **Mask caching**: Proper LRU eviction with dual bounds (entry count +
   byte budget), thread-safe OrderedDict operations.
7. **Data pipeline**: Cache schema v13 with comprehensive integrity checks
   (source hash, bin hash, doc boundaries, near-duplicate detection).
8. **Statistical methodology**: Proper paired t-test, bootstrap CI,
   Shapley decomposition, equivalence testing (TOST).
9. **NaN diagnostics**: Systematic checklist (data → code → precision →
   optimization) with activation auditing and fp32 isolation recheck.
10. **Reparameterization analysis**: Thorough documentation of c=log(n*max_p)
    normalization and its relationship to raw log max_p parameterization.

## Previous Fix Verification

All previously identified and fixed issues verified correct in current codebase.

## Conclusion

The codebase is exceptionally well-maintained with extensive defensive
programming, rigorous statistical methodology, and comprehensive test
coverage. No bugs or methodology issues identified in this review.

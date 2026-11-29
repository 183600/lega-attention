# Code Review 2026-11-29 08:00 — Automated Agent Review

## Summary

Comprehensive code review of lega-attention repository. No bugs or research
methodology issues found.

## Checks Performed

- Syntax validation (py_compile): No errors in any Python file
- `model.eval()`/`model.train()` patterns: All correct
  - `lega/evaluate.py`: Uses `@eval_mode` decorator with `was_training` flag
  - `lega/ablate.py`: Uses `was_training` flag with proper `finally` restoration
  - `lega/train.py`: Correct eval/train transitions with `was_training` flag
  - `lega/sanity.py`: Correct eval/train state management
- Statistical methods:
  - `t_critical_95()`: Correct bisection root-finding with numerical validation
  - `bootstrap_mean_ci()`: Correct percentile bootstrap with scale normalization
    for overflow prevention
  - `wilson_score_ci()`: Correct Wilson score interval for binary proportions
  - `paired_t_test()`: Correct paired t with Welch-Satterthwaite df
  - `paired_sign_flip_test()`: Correct exact/Monte-Carlo randomization test
- RoPE implementation: Correct rotate_half with proper autograd handling
- Chunked linear CE: Correctly handles ignore_index=-100, numerical stability
- Factorial/Shapley decomposition:
  - Correct 2^3 cell mapping and Shapley formula implementation
  - Proper scale-invariant normalization (v = -log(PPL) for ratio-scale metrics)
  - Efficiency, symmetry, and null-player properties correctly implemented
- Data leakage patterns: Not found (extensive split isolation and contamination
  auditing in place)
- Division by zero: All critical paths guarded with consistent patterns
- Attention gate computation: All variants (lega, lega_no_*, lega_*_only,
  lega_placebo, null_zero, etc.) correctly implemented per documented formulas
- PYTHONHASHSEED bootstrap: Correct idempotent re-exec with guard

## Conclusion

The codebase is well-maintained with extensive defensive programming and
rigorous statistical methodology. No new issues identified in this review.

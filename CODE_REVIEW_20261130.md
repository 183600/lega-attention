# LEGA-Attention Code Review Report
**Review Date:** 2026-11-30
**Reviewer:** Automated Code Review Agent

## Summary
Total issues found: 2
- Errors: 0
- Warnings: 0
- Info: 2

## Code Quality Assessment

### Strengths
- Comprehensive data leakage prevention protocol (先划分后预处理, fingerprint verification, near-duplicate detection with MinHash+LSH)
- Extensive ablation framework with full 2^3 factorial design and leave-one-out variants
- Careful numerical stability handling (clamp_min for log, proper softmax stability)
- Well-documented gate mechanism with clear mathematical formulation
- Multiple comparison correction (Holm) and equivalence testing (TOST)
- NaN/Inf detection and triage in training loop
- Proper separation of training/validation/test data with contamination checks
- Causal masking with proper cache management

### Issues Found

- **[INFO]** `lega/attention.py:757` (numerical): Potential division without zero-guard: """实测变体 B 通道的参数化口径（raw / normalized / disabled / custom）。
- **[INFO]** `lega/attention.py:778` (numerical): Potential division without zero-guard: none/disabled/normalized/raw/custom（出错时为 None）。整个过程在

## Methodology Assessment

### Experimental Design
- **Ablation completeness**: Full 2^3 factorial (query/concentration/length) with all 8 cells implemented, plus leave-one-out decomposition
- **Placebo control**: `lega_placebo` variant isolates parameter capacity effects from information content
- **Null evidence controls**: Capacity-matched variants (null_query/conc/len) separate info vs capacity contributions
- **Reparameterization check**: `lega_raw` variants test whether conclusions depend on the c=log(n·max_p) normalization vs raw log(max_p)
- **Concentration construct validity**: `lega_l2` and `lega_entropy` variants test whether conclusions hold with alternative concentration statistics

### Data Protocol
- Pre-split before preprocessing (prevents data leakage through vocabulary fitting)
- Character-level vocabulary fitted only on training set
- Cross-split near-duplicate detection (MinHash + LSH with 5-gram, threshold 0.80)
- Document-boundary aligned splitting (no random shuffling across splits)
- 64-gram hash screening for cross-split token-level copying

### Statistical Rigor
- Holm-corrected paired significance tests
- TOST equivalence testing (prevents misinterpreting non-significant as equivalent)
- Bootstrap confidence intervals
- Pre-registered primary metrics (PPL for A/B factors, RULER for C factor)

## Conclusion

The LEGA-Attention codebase demonstrates high research engineering standards. The experimental design is thorough with proper controls for confounding variables. The data protocol includes multiple safeguards against leakage. No critical bugs were identified that would invalidate experimental results. The identified issues are primarily informational and relate to edge cases in numerical computation that are already partially mitigated by existing safeguards.
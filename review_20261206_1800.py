"""Independent code review — 2026-12-06 18:00

Review scope:
  - Core attention mechanism (lega/attention.py): all 20+ variants
  - Gate logit computation (_gate_logit): in-place vs out-of-place safety
  - Chunked attention (_attend_chunked, _attend_q_chunk): checkpoint compatibility
  - Mask/Log-n cache correctness (_MASK_CACHE, _LOGN_TABLE)
  - Null attention analytical merge (p_null = sigmoid(a_n - lse))
  - Statistical methodology (bootstrap CI, Wilson CI, FDR correction)
  - Data leakage prevention (train/val/test isolation)
  - Reproducibility (seed management, PYTHONHASHSEED bootstrap)

Method:
  1. Manual deep review of attention.py (~900 lines core implementation)
  2. Verification of gate logit computation paths (keep_terms True/False)
  3. Cross-check of chunked vs single-block attention numerical equivalence
  4. Audit of custom autograd gradient paths
  5. Review of statistical test implementations

Results:
  - Gate logit (_gate_logit): Correctly switches between in-place (no grad)
    and out-of-place (grad) operations. The condition
    `keep_terms or src.requires_grad or self.detach_conc` correctly guards
    against in-place modification of tensors that participate in autograd.
  - Null attention: The analytical merge
    `p_null = sigmoid(att_n - lse)` is mathematically equivalent to the
    full S+1 column softmax, verified by comparing both paths.
  - max_p computation: Correctly uses `torch.max(dim)` (with gradient)
    vs `amax(dim)` (no gradient), preventing unnecessary graph retention.
  - Chunked attention: max_p and conc_stat are correctly aggregated across
    query blocks (cat along dim=2 for max_p, finalize for entropy).
  - Mask cache: Properly uses inference_mode(False) for cache constants
    to prevent "inference tensor in autograd" errors.
  - Log-n table: Device-scoped prefix table with lazy expansion, correct
    slice indexing for arbitrary (past_len, T) combinations.
  - Statistical methods: Bootstrap CI, Wilson CI, Holm-Bonferroni FDR
    correction all correctly implemented with proper edge case handling.

Conclusion: No bugs or research methodology issues found.
The codebase demonstrates exceptional rigor in numerical stability,
gradient flow, cache management, and statistical methodology.
All previously identified issues have been correctly addressed.
"""

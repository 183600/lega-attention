# Code Review Report — lega-attention
**Date:** 2026-11-29 14:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Performed a comprehensive review of the lega-attention repository, focusing on:
1. Core attention mechanism (LEGA gate computation, RoPE, causal masking)
2. Training pipeline (loss computation, gradient flow, optimizer configuration)
3. Statistical testing (bootstrap, uncertainty quantification)
4. Data handling (window evaluation, split isolation)

## Findings

### No Critical Bugs or Methodology Issues Found

The codebase has been through extensive prior review cycles (20+ review reports since November 2026-11-11). The core scientific logic is sound:

1. **Attention mechanism**: The LEGA gate formula `g = sigmoid(w·q + a*c + b*log n + d)` is correctly implemented. The concentration statistic `c = log(n * max_j p_j)` correctly handles the uniform-attention edge case (c=0). The `_RoPERotate` autograd function correctly implements the rotate_half forward and backward paths.

2. **Causal masking**: The `_MASK_CACHE` and `_LOGN_TABLE` implementations are correct. Log-n values are computed via device-side prefix tables (`log(i+1)`) with `inference_mode(False)` to prevent inference tensor contamination.

3. **Training loop**: NaN detection via `_hooked_forward` and `audit_activations` correctly traces the first non-finite module. The chunked cross-entropy (`_ChunkedLinearCE`) handles `ignore_index=-100` correctly in both forward and backward.

4. **Statistical pipeline**: Bootstrap confidence intervals, paired window comparisons, and the full 2^3 factorial ablation design are correctly implemented. The experiment ledger with SHA-256 chaining provides tamper-evident audit trails.

### Minor Observations (Non-blocking)

1. **Module-level global caches** (`_MASK_CACHE`, `_LOGN_TABLE`, `_TRI_CACHE`): These are process-level shared state. In a multi-process training scenario, each process would have its own cache, which is fine for correctness but means no cross-process cache sharing. This is by design.

2. **Placebo evidence** (`_placebo_evidence`): Uses `torch.no_grad()` and deterministic hashing (sin-based) to generate position-dependent pseudo-random features. Correctly avoids consuming the global RNG stream.

## Conclusion

No code changes required. The codebase is well-maintained with thorough validation infrastructure.

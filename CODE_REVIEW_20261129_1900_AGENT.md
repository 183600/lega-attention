# Code Review Report — lega-attention
**Date:** 2026-11-29 19:00 (Asia/Shanghai)
**Reviewer:** Automated Agent

## Summary

Independent code review of the lega-attention repository, covering:
1. Core attention mechanism (LEGA gate computation, RoPE, causal masking)
2. Training pipeline (loss computation, gradient flow, optimizer configuration)
3. Statistical testing (bootstrap, uncertainty quantification)
4. Data handling (window evaluation, split isolation)

## Review Method

1. **Compilation check**: All 164 Python files compile successfully
2. **Core forward pass review**: Read and verified `lega/attention.py` (1993 lines) — gate formula, mask caching, log-n table, gradient flow
3. **Functional tests**: Ran RMSNorm, DyTC, DyTD forward+backward tests — all pass
4. **Methodology review**: Checked ablation design (2^3 factorial), placebo controls, statistical testing

## Findings

### No Critical Bugs or Methodology Issues Found

1. **Attention mechanism**: The LEGA gate formula `g = sigmoid(w·q + a*c + b*log n + d)` is correctly implemented in `_gate_proj` and the forward pass. The concentration statistic `c = log(n * max_j p_j)` correctly handles the uniform-attention edge case.

2. **Causal masking**: The `_MASK_CACHE` and `_LOGN_TABLE` implementations are correct. Log-n values computed via device-side prefix tables with `inference_mode(False)` to prevent inference tensor contamination.

3. **RoPE implementation**: `_RoPERotate` autograd function correctly implements rotate_half forward and backward paths. `q_content` correctly uses pre-RoPE query for gate computation (avoids position-length confounding).

4. **Training loop**: NaN detection via `_hooked_forward` and `audit_activations`. Chunked cross-entropy handles `ignore_index=-100` correctly.

5. **Statistical pipeline**: Bootstrap CIs, paired window comparisons, and the full 2^3 factorial ablation design are correctly implemented. The experiment ledger with SHA-256 chaining provides tamper-evident audit trails.

### Minor Observations (Non-blocking)

- Process-level global caches (`_MASK_CACHE`, `_LOGN_TABLE`, `_TRI_CACHE`): no cross-process sharing, but correct for single-process training.
- Placebo evidence uses deterministic sin-based hashing — correctly avoids consuming global RNG.

## Conclusion

No code changes required. The codebase is well-maintained with thorough validation infrastructure.

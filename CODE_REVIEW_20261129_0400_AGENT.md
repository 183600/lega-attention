# Code Review Report — lega-attention
**Date:** 2026-11-29 04:00 UTC+8  
**Reviewer:** Automated Agent (Independent Audit)  
**Branch:** main (dd1ba50)  
**Scope:** Full codebase audit — attention.py, model.py, train.py, data.py, evaluate.py

## Summary

Comprehensive independent audit of the lega-attention codebase found **no bugs or scientific methodology issues** requiring code changes. The codebase demonstrates exceptional defensive programming and scientific rigor.

## Detailed Assessment

### Attention Module (lega/attention.py)
- **Gate logit computation**: The `_gate_logit` method correctly handles all variant combinations. In-place operations (`addcmul_`, `sigmoid_`) are used only on tensors that are exclusively owned by the current forward pass, preserving autograd correctness.
- **Concentration evidence**: `c = log(n * max_j p_j)` is correctly computed with `clamp_min(1e-30)` to prevent log(0). The `_finalize_conc_evidence` method properly handles entropy-mode via `exp()` restoration.
- **Cache management**: LRU mask cache, log-n prefix table, and triangular cache all have proper eviction policies with byte-size bounds. Cross-device isolation is naturally maintained by device-keyed caches.
- **Chunked attention**: The `_attend_chunked` method correctly handles checkpoint re-computation with locally-scoped accumulator lists (preventing stale closure references during backward re-computation).

### Model Module (lega/model.py)
- **RoPE**: The `_RoPERotate` autograd function correctly implements rotate_half with proper sign conventions in both forward and backward.
- **ChunkedLinearCE**: The custom autograd function properly handles `ignore_index` masking, including the backward pass where ignored positions receive zero gradient.
- **Weight sharing**: `lm_head.weight = self.tok_emb.weight` is correctly maintained, with `_cast_weight_cached` handling autocast dtype conversion.

### Training Module (lega/train.py)
- **NaN triage**: Multi-stage diagnostic pipeline (data → code → precision → optimization) with activation auditing and precision isolation re-checks.
- **Early stopping**: Correctly uses relative improvement threshold with CI-aware noise filtering.
- **Gradient accumulation**: Loss is correctly divided by `grad_accum` with proper device-side accumulation.

### Data Module (lega/data.py)
- **Leakage prevention**: Document-boundary encoding, near-duplicate decontamination, 64-gram overlap scanning.
- **Split integrity**: Train/val/test disjointness enforced at group, paragraph, and line-prefix levels.

## Scientific Methodology
- Full 2^3 factorial ablation matrix with proper factor activation tables
- Placebo control (lega_placebo) isolates capacity from information effects
- Null evidence controls separate parameter count from information contribution
- Reparameterization analysis (lega_raw variants) tests conclusion robustness

## Verdict
**No action required.** The codebase is well-maintained with thorough defensive programming, extensive validation, and sound scientific methodology.

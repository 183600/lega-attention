# Code Review Report: lega-attention

**Date:** 2026-12-03 19:00 CST
**Files Reviewed:** 164
**Total Findings:** 410

## Summary

| Severity | Count |
|----------|-------|
| High | 84 |
| Medium | 249 |
| Low | 77 |

## Findings

### 1. [HIGH] gradient — test_attention.py:346

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 346  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 2. [HIGH] gradient — test_model.py:744

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 744  
**Description:** .item() called on tensor in loss computation - breaks gradient flow  
**Suggestion:** Remove .item() call; use tensor directly for backpropagation  

### 3. [HIGH] numerical — bayes.py:177

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 177  
**Description:** log() call without zero-protection: log_sd = math.log(sd_z)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 4. [HIGH] numerical — bayes.py:177

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 177  
**Description:** log() call without zero-protection: log_sd = math.log(sd_z)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 5. [HIGH] numerical — bayes.py:181

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 181  
**Description:** log() call without zero-protection: -0.5 * n * math.log(2.0 * math.pi) - n * log_sigma - ss0 / (2.0 * sigma**2)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 6. [HIGH] numerical — bayes.py:181

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 181  
**Description:** log() call without zero-protection: -0.5 * n * math.log(2.0 * math.pi) - n * log_sigma - ss0 / (2.0 * sigma**2)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 7. [HIGH] numerical — bayes.py:190

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 190  
**Description:** log() call without zero-protection: -0.5 * n * math.log(2.0 * math.pi)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 8. [HIGH] numerical — bayes.py:190

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 190  
**Description:** log() call without zero-protection: -0.5 * n * math.log(2.0 * math.pi)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 9. [HIGH] numerical — bayes.py:195

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 195  
**Description:** log() call without zero-protection: log_l0 = _logsumexp(loglik0) - math.log(n_sigma)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 10. [HIGH] numerical — bayes.py:195

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 195  
**Description:** log() call without zero-protection: log_l0 = _logsumexp(loglik0) - math.log(n_sigma)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 11. [HIGH] numerical — bayes.py:196

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 196  
**Description:** log() call without zero-protection: log_l1 = _logsumexp(loglik1.ravel()) - math.log(n_sigma * n_delta)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 12. [HIGH] numerical — bayes.py:196

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 196  
**Description:** log() call without zero-protection: log_l1 = _logsumexp(loglik1.ravel()) - math.log(n_sigma * n_delta)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 13. [HIGH] numerical — bayes.py:278

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 278  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(100.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 14. [HIGH] numerical — bayes.py:278

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 278  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(100.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 15. [HIGH] numerical — bayes.py:280

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 280  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(30.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 16. [HIGH] numerical — bayes.py:280

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 280  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(30.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 17. [HIGH] numerical — bayes.py:282

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 282  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(10.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 18. [HIGH] numerical — bayes.py:282

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 282  
**Description:** log() call without zero-protection: if log_bf10 >= math.log(10.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 19. [HIGH] numerical — bayes.py:284

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 284  
**Description:** log() call without zero-protection: if log_bf10 > math.log(3.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 20. [HIGH] numerical — bayes.py:284

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 284  
**Description:** log() call without zero-protection: if log_bf10 > math.log(3.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 21. [HIGH] numerical — bayes.py:286

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 286  
**Description:** log() call without zero-protection: if log_bf10 >= -math.log(3.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 22. [HIGH] numerical — bayes.py:286

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 286  
**Description:** log() call without zero-protection: if log_bf10 >= -math.log(3.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 23. [HIGH] numerical — bayes.py:288

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 288  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(10.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 24. [HIGH] numerical — bayes.py:288

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 288  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(10.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 25. [HIGH] numerical — bayes.py:290

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 290  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(30.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 26. [HIGH] numerical — bayes.py:290

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 290  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(30.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 27. [HIGH] numerical — bayes.py:292

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 292  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(100.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 28. [HIGH] numerical — bayes.py:292

**File:** `/root/userdata/workspace/lega-attention/lega/bayes.py`  
**Line:** 292  
**Description:** log() call without zero-protection: if log_bf10 > -math.log(100.0):  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 29. [HIGH] numerical — equivalence.py:598

**File:** `/root/userdata/workspace/lega-attention/lega/equivalence.py`  
**Line:** 598  
**Description:** log() call without zero-protection: log_rel = math.log(rel)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 30. [HIGH] numerical — equivalence.py:598

**File:** `/root/userdata/workspace/lega-attention/lega/equivalence.py`  
**Line:** 598  
**Description:** log() call without zero-protection: log_rel = math.log(rel)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 31. [HIGH] numerical — equivalence.py:605

**File:** `/root/userdata/workspace/lega-attention/lega/equivalence.py`  
**Line:** 605  
**Description:** log() call without zero-protection: log_rel = math.log(rel)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 32. [HIGH] numerical — equivalence.py:605

**File:** `/root/userdata/workspace/lega-attention/lega/equivalence.py`  
**Line:** 605  
**Description:** log() call without zero-protection: log_rel = math.log(rel)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 33. [HIGH] numerical — factorial.py:105

**File:** `/root/userdata/workspace/lega-attention/lega/factorial.py`  
**Line:** 105  
**Description:** log() call without zero-protection: return -math.log(value)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 34. [HIGH] numerical — factorial.py:105

**File:** `/root/userdata/workspace/lega-attention/lega/factorial.py`  
**Line:** 105  
**Description:** log() call without zero-protection: return -math.log(value)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 35. [HIGH] numerical — lengthcalib.py:222

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 222  
**Description:** log() call without zero-protection: "log_max_p": float(math.log(mp)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 36. [HIGH] numerical — lengthcalib.py:222

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 222  
**Description:** log() call without zero-protection: "log_max_p": float(math.log(mp)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 37. [HIGH] numerical — lengthcalib.py:224

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 224  
**Description:** log() call without zero-protection: "c": float(ln + math.log(mp)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 38. [HIGH] numerical — lengthcalib.py:224

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 224  
**Description:** log() call without zero-protection: "c": float(ln + math.log(mp)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 39. [HIGH] numerical — sanity.py:397

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 397  
**Description:** log() call without zero-protection: "log_vocab": math.log(model.vocab_size),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 40. [HIGH] numerical — sanity.py:397

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 397  
**Description:** log() call without zero-protection: "log_vocab": math.log(model.vocab_size),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 41. [HIGH] numerical — sanity.py:649

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 649  
**Description:** log() call without zero-protection: log_vocab = math.log(model.vocab_size)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 42. [HIGH] numerical — sanity.py:649

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 649  
**Description:** log() call without zero-protection: log_vocab = math.log(model.vocab_size)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 43. [HIGH] numerical — train.py:1869

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 1869  
**Description:** log() call without zero-protection: wb.log(  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 44. [HIGH] numerical — train.py:2046

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 2046  
**Description:** log() call without zero-protection: wb.log(  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 45. [HIGH] numerical — utils.py:1015

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1015  
**Description:** log() call without zero-protection: lr = log_front + math.log(cf) - math.log(a)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 46. [HIGH] numerical — utils.py:1015

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1015  
**Description:** log() call without zero-protection: lr = log_front + math.log(cf) - math.log(a)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 47. [HIGH] numerical — utils.py:1020

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1020  
**Description:** log() call without zero-protection: lr = log_front + math.log(cf) - math.log(b)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 48. [HIGH] numerical — utils.py:1020

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1020  
**Description:** log() call without zero-protection: lr = log_front + math.log(cf) - math.log(b)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 49. [HIGH] numerical — utils.py:1530

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1530  
**Description:** log() call without zero-protection: root_n = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 50. [HIGH] numerical — utils.py:1530

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1530  
**Description:** log() call without zero-protection: root_n = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 51. [HIGH] numerical — utils.py:1586

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1586  
**Description:** log() call without zero-protection: sqrt_n = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 52. [HIGH] numerical — utils.py:1586

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1586  
**Description:** log() call without zero-protection: sqrt_n = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 53. [HIGH] numerical — test_ablation_methods.py:293

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 293  
**Description:** log() call without zero-protection: expected = math.log(0.8 / 0.2)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 54. [HIGH] numerical — test_ablation_methods.py:293

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 293  
**Description:** log() call without zero-protection: expected = math.log(0.8 / 0.2)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 55. [HIGH] numerical — test_ablation_methods.py:329

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 329  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 4), math.log(4.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 56. [HIGH] numerical — test_ablation_methods.py:329

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 329  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 4), math.log(4.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 57. [HIGH] numerical — test_attention.py:134

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 134  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 1), math.log(8.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 58. [HIGH] numerical — test_attention.py:134

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 134  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 1), math.log(8.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 59. [HIGH] numerical — test_pipeline_sampling.py:785

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_sampling.py`  
**Line:** 785  
**Description:** log() call without zero-protection: "val_loss": math.log(17.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 60. [HIGH] numerical — test_pipeline_sampling.py:785

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_sampling.py`  
**Line:** 785  
**Description:** log() call without zero-protection: "val_loss": math.log(17.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 61. [HIGH] numerical — test_pipeline_sampling.py:863

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_sampling.py`  
**Line:** 863  
**Description:** log() call without zero-protection: "val_loss": math.log(10.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 62. [HIGH] numerical — test_pipeline_sampling.py:863

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_sampling.py`  
**Line:** 863  
**Description:** log() call without zero-protection: "val_loss": math.log(10.0),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 63. [HIGH] numerical — test_reparameterization.py:129

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 129  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 1), math.log(8.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 64. [HIGH] numerical — test_reparameterization.py:129

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 129  
**Description:** log() call without zero-protection: log_n = torch.full((1, 1, 1), math.log(8.0))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 65. [HIGH] numerical — test_reparameterization.py:131

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 131  
**Description:** log() call without zero-protection: ("lega_raw_conc_only", 0.5 * math.log(0.25)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 66. [HIGH] numerical — test_reparameterization.py:131

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 131  
**Description:** log() call without zero-protection: ("lega_raw_conc_only", 0.5 * math.log(0.25)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 67. [HIGH] numerical — test_reparameterization.py:132

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 132  
**Description:** log() call without zero-protection: ("lega_raw_no_query", 0.5 * math.log(0.25) - 0.25 * math.log(8.0)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 68. [HIGH] numerical — test_reparameterization.py:132

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 132  
**Description:** log() call without zero-protection: ("lega_raw_no_query", 0.5 * math.log(0.25) - 0.25 * math.log(8.0)),  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 69. [HIGH] numerical — power.py:127

**File:** `/root/userdata/workspace/lega-attention/lega/design/power.py`  
**Line:** 127  
**Description:** log() call without zero-protection: root = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 70. [HIGH] numerical — power.py:127

**File:** `/root/userdata/workspace/lega-attention/lega/design/power.py`  
**Line:** 127  
**Description:** log() call without zero-protection: root = math.exp(0.5 * math.log(n))  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 71. [HIGH] numerical — comparisons.py:2521

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 2521  
**Description:** log() call without zero-protection: (s, math.log(a), math.log(b)) for s, a, b in ppl_obs if a > 0 and b > 0  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 72. [HIGH] numerical — comparisons.py:2521

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 2521  
**Description:** log() call without zero-protection: (s, math.log(a), math.log(b)) for s, a, b in ppl_obs if a > 0 and b > 0  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 73. [HIGH] numerical — curves.py:25

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/curves.py`  
**Line:** 25  
**Description:** log() call without zero-protection: log_vocab = _math.log(vocab)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 74. [HIGH] numerical — curves.py:25

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/curves.py`  
**Line:** 25  
**Description:** log() call without zero-protection: log_vocab = _math.log(vocab)  
**Suggestion:** Use torch.log(x + 1e-8) or torch.log(x.clamp(min=1e-8))  

### 75. [HIGH] runtime — experiment.py:1

**File:** `/root/userdata/workspace/lega-attention/lega/experiment.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 76. [HIGH] runtime — lengtheffect.py:1

**File:** `/root/userdata/workspace/lega-attention/lega/lengtheffect.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 77. [HIGH] runtime — positional.py:1

**File:** `/root/userdata/workspace/lega-attention/lega/positional.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 78. [HIGH] runtime — test_artifacts.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_artifacts.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 79. [HIGH] runtime — test_docker_repro.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_docker_repro.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 80. [HIGH] runtime — test_experiment.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_experiment.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 81. [HIGH] runtime — test_lengthcalib.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_lengthcalib.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 82. [HIGH] runtime — test_pipeline_audit.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_audit.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 83. [HIGH] runtime — test_pipeline_train.py:1

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_train.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 84. [HIGH] runtime — sections.py:1

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/report/sections.py`  
**Line:** 1  
**Description:** File uses torch but doesn't import it  
**Suggestion:** Add 'import torch' at the top of the file  

### 85. [MEDIUM] logic — ablate.py:954

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 954  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 86. [MEDIUM] logic — lengthcalib.py:196

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 196  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 87. [MEDIUM] logic — lengthcalib.py:197

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 197  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 88. [MEDIUM] logic — lengthcalib.py:201

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 201  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 89. [MEDIUM] logic — lengthcalib.py:203

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 203  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 90. [MEDIUM] logic — lengthppl.py:191

**File:** `/root/userdata/workspace/lega-attention/lega/lengthppl.py`  
**Line:** 191  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 91. [MEDIUM] logic — sanity.py:607

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 607  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 92. [MEDIUM] logic — sanity.py:636

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 636  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 93. [MEDIUM] logic — sanity.py:208

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 208  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 94. [MEDIUM] logic — train.py:929

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 929  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 95. [MEDIUM] logic — train.py:1024

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 1024  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 96. [MEDIUM] logic — train.py:1027

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 1027  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 97. [MEDIUM] logic — train.py:931

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 931  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 98. [MEDIUM] logic — test_ablation_methods.py:283

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 283  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 99. [MEDIUM] logic — test_ablation_methods.py:288

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 288  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 100. [MEDIUM] logic — test_ablation_methods.py:296

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 296  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 101. [MEDIUM] logic — test_ablation_methods.py:443

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 443  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 102. [MEDIUM] logic — test_attention.py:116

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 116  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 103. [MEDIUM] logic — test_model.py:861

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 861  
**Description:** .detach() called on already-scalar value - possible logic error  
**Suggestion:** Check if detach is needed; the value may already be a Python scalar  

### 104. [MEDIUM] methodology — ablate.py:91

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 91  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 105. [MEDIUM] methodology — ablate.py:1578

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1578  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 106. [MEDIUM] methodology — ablate.py:1602

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1602  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 107. [MEDIUM] methodology — analysis.py:411

**File:** `/root/userdata/workspace/lega-attention/lega/analysis.py`  
**Line:** 411  
**Description:** softmax without explicit dim parameter: max_p 来自 softmax、g 来自 sigmoid，越界值只可能是损坏/伪造记录。  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 108. [MEDIUM] methodology — attention.py:400

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 400  
**Description:** softmax without explicit dim parameter: 训练态显式路径的 softmax 反向依赖其输出，保留的是输出概率本身：AMP  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 109. [MEDIUM] methodology — attention.py:401

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 401  
**Description:** softmax without explicit dim parameter: （autocast）与 CPU 下 softmax 强制升 fp32，因此即使输入为 fp16/bf16，  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 110. [MEDIUM] methodology — attention.py:1198

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1198  
**Description:** softmax without explicit dim parameter: def _softmax_reuse(self, att: torch.Tensor) -> torch.Tensor:  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 111. [MEDIUM] methodology — attention.py:1223

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1223  
**Description:** softmax without explicit dim parameter: 的 max_j p_j（null 变体已按联合 softmax 口径并入空槽）；conc_stat 为  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 112. [MEDIUM] methodology — attention.py:1230

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1230  
**Description:** softmax without explicit dim parameter: 全块不可见的尾列既不参与打分也不参与 softmax，数学上与先算全量再做整列  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 113. [MEDIUM] methodology — attention.py:1238

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1238  
**Description:** softmax without explicit dim parameter: o = (softmax(att) @ v) * (1 - p_null) + p_null * v_null  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 114. [MEDIUM] methodology — attention.py:1239

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1239  
**Description:** softmax without explicit dim parameter: 与先 cat 再做联合 softmax 的语义逐项等价（softmax/cat 的尺度因子恰好  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 115. [MEDIUM] methodology — attention.py:1265

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1265  
**Description:** softmax without explicit dim parameter: p = self._softmax_reuse(att)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 116. [MEDIUM] methodology — attention.py:1628

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1628  
**Description:** softmax without explicit dim parameter: S = n_real  # null 槽以 lse(a·w_null) 解析地计入 softmax 归一化  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 117. [MEDIUM] methodology — attention.py:1859

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 1859  
**Description:** softmax without explicit dim parameter: p = self._softmax_reuse(att)  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 118. [MEDIUM] methodology — budget_sensitivity.py:177

**File:** `/root/userdata/workspace/lega-attention/lega/budget_sensitivity.py`  
**Line:** 177  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 119. [MEDIUM] methodology — curves.py:1033

**File:** `/root/userdata/workspace/lega-attention/lega/curves.py`  
**Line:** 1033  
**Description:** softmax without explicit dim parameter: "训练已失效：按数据 → 代码(log(0)/除零/softmax 溢出) → 混合精度下溢 "  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 120. [MEDIUM] methodology — discovery.py:189

**File:** `/root/userdata/workspace/lega-attention/lega/discovery.py`  
**Line:** 189  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 121. [MEDIUM] methodology — discovery.py:266

**File:** `/root/userdata/workspace/lega-attention/lega/discovery.py`  
**Line:** 266  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 122. [MEDIUM] methodology — discovery.py:284

**File:** `/root/userdata/workspace/lega-attention/lega/discovery.py`  
**Line:** 284  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 123. [MEDIUM] methodology — discovery.py:286

**File:** `/root/userdata/workspace/lega-attention/lega/discovery.py`  
**Line:** 286  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 124. [MEDIUM] methodology — doc_strata.py:45

**File:** `/root/userdata/workspace/lega-attention/lega/doc_strata.py`  
**Line:** 45  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 125. [MEDIUM] methodology — doc_strata.py:201

**File:** `/root/userdata/workspace/lega-attention/lega/doc_strata.py`  
**Line:** 201  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 126. [MEDIUM] methodology — evaluate.py:660

**File:** `/root/userdata/workspace/lega-attention/lega/evaluate.py`  
**Line:** 660  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 127. [MEDIUM] methodology — evaluate.py:779

**File:** `/root/userdata/workspace/lega-attention/lega/evaluate.py`  
**Line:** 779  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 128. [MEDIUM] methodology — evaluate.py:783

**File:** `/root/userdata/workspace/lega-attention/lega/evaluate.py`  
**Line:** 783  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 129. [MEDIUM] methodology — length_null.py:49

**File:** `/root/userdata/workspace/lega-attention/lega/length_null.py`  
**Line:** 49  
**Description:** softmax without explicit dim parameter: raise ValueError(f"长度必须 >= 2（否则 softmax 只有一项），收到 {value}")  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 130. [MEDIUM] methodology — length_null.py:109

**File:** `/root/userdata/workspace/lega-attention/lega/length_null.py`  
**Line:** 109  
**Description:** softmax without explicit dim parameter: """返回 ``n_trials`` 个 c = log(n) + log(max softmax p) 样本。"""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 131. [MEDIUM] methodology — model.py:131

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 131  
**Description:** softmax without explicit dim parameter: 前向逐块计算 logits 与 loss，并按 softmax - onehot 的闭式解在同一分块  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 132. [MEDIUM] methodology — model.py:177

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 177  
**Description:** softmax without explicit dim parameter: """逐位置 CE 的闭式计算：softmax 就地写入 lcf，按目标位置取概率再取  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 133. [MEDIUM] methodology — model.py:180

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 180  
**Description:** softmax without explicit dim parameter: 与 F.cross_entropy(reduction="none") 数值等价（softmax 内部 max 平移，  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 134. [MEDIUM] methodology — model.py:181

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 181  
**Description:** softmax without explicit dim parameter: 数值稳定）。softmax 就地写入 lcf，调用方可直接把它用作 dL/dlogits  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 135. [MEDIUM] methodology — model.py:182

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 182  
**Description:** softmax without explicit dim parameter: 的 softmax 项（cross-entropy 对 logits 的梯度 = softmax - onehot），  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 136. [MEDIUM] methodology — multiverse.py:23

**File:** `/root/userdata/workspace/lega-attention/lega/multiverse.py`  
**Line:** 23  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 137. [MEDIUM] methodology — postrun.py:95

**File:** `/root/userdata/workspace/lega-attention/lega/postrun.py`  
**Line:** 95  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 138. [MEDIUM] methodology — postrun.py:96

**File:** `/root/userdata/workspace/lega-attention/lega/postrun.py`  
**Line:** 96  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 139. [MEDIUM] methodology — postrun.py:309

**File:** `/root/userdata/workspace/lega-attention/lega/postrun.py`  
**Line:** 309  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 140. [MEDIUM] methodology — sample_efficiency.py:47

**File:** `/root/userdata/workspace/lega-attention/lega/sample_efficiency.py`  
**Line:** 47  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 141. [MEDIUM] methodology — sample_efficiency.py:245

**File:** `/root/userdata/workspace/lega-attention/lega/sample_efficiency.py`  
**Line:** 245  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 142. [MEDIUM] methodology — testreuse.py:69

**File:** `/root/userdata/workspace/lega-attention/lega/testreuse.py`  
**Line:** 69  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 143. [MEDIUM] methodology — testreuse.py:79

**File:** `/root/userdata/workspace/lega-attention/lega/testreuse.py`  
**Line:** 79  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 144. [MEDIUM] methodology — testreuse.py:108

**File:** `/root/userdata/workspace/lega-attention/lega/testreuse.py`  
**Line:** 108  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 145. [MEDIUM] methodology — testreuse.py:109

**File:** `/root/userdata/workspace/lega-attention/lega/testreuse.py`  
**Line:** 109  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 146. [MEDIUM] methodology — train.py:106

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 106  
**Description:** softmax without explicit dim parameter: """按模块在计算图中的位置给出 log(0)/除零/softmax 溢出的排查指向。"""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 147. [MEDIUM] methodology — train.py:112

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 112  
**Description:** softmax without explicit dim parameter: "（已 clamp_min(1e-30)）、score 缩放、除零与 softmax 溢出"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 148. [MEDIUM] methodology — train.py:177

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 177  
**Description:** softmax without explicit dim parameter: 而来，还是某个算子在**有限输入**上产生（log(0)、除零、softmax 溢出、  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 149. [MEDIUM] methodology — train.py:182

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 182  
**Description:** softmax without explicit dim parameter: 排查指向（softmax/log/归一化/投影）；  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 150. [MEDIUM] methodology — train.py:184

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 184  
**Description:** softmax without explicit dim parameter: 更早的算子（如 attention 内部的函数式 softmax/log）；  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 151. [MEDIUM] methodology — train.py:264

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 264  
**Description:** softmax without explicit dim parameter: "输入数据，按模块名检查该模块内部的 log/除零/softmax 路径"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 152. [MEDIUM] methodology — train.py:528

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 528  
**Description:** softmax without explicit dim parameter: "除零与 softmax 数值溢出路径；注意力核心 → 检查 score 缩放；"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 153. [MEDIUM] methodology — train.py:531

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 531  
**Description:** softmax without explicit dim parameter: "交叉熵经 log_softmax（数值稳定），除法处均有 clamp_min 兜底"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 154. [MEDIUM] methodology — train.py:648

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 648  
**Description:** softmax without explicit dim parameter: "的模块）再对照非有限参数列表，复核该层 log(0)/除零/softmax 溢出路径"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 155. [MEDIUM] methodology — utils.py:1368

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1368  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 156. [MEDIUM] methodology — test_ablation_methods.py:13

**File:** `/root/userdata/workspace/lega-attention/tests/test_ablation_methods.py`  
**Line:** 13  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 157. [MEDIUM] methodology — test_analysis.py:498

**File:** `/root/userdata/workspace/lega-attention/tests/test_analysis.py`  
**Line:** 498  
**Description:** softmax without explicit dim parameter: """max_p/g 越界不可能来自 softmax/sigmoid，不能伪造集中率或完美校准。"""  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 158. [MEDIUM] methodology — test_attention.py:12

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 159. [MEDIUM] methodology — test_attention.py:53

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 53  
**Description:** softmax without explicit dim parameter: torch.nn.init.zeros_(m.wk.weight)  # q·k = 0 → softmax 均匀  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 160. [MEDIUM] methodology — test_attention.py:546

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 546  
**Description:** softmax without explicit dim parameter: """null_zero 的 SDPA 快路也必须并入空槽，不能只对真实键做 softmax。  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 161. [MEDIUM] methodology — test_controlled_dimension.py:15

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 15  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 162. [MEDIUM] methodology — test_controlled_dimension.py:21

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 21  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 163. [MEDIUM] methodology — test_controlled_dimension.py:186

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 186  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 164. [MEDIUM] methodology — test_datacheck_bins.py:461

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 461  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 165. [MEDIUM] methodology — test_datacheck_bins.py:466

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 466  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 166. [MEDIUM] methodology — test_datacheck_bins.py:468

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 468  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 167. [MEDIUM] methodology — test_datacheck_bins.py:480

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 480  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 168. [MEDIUM] methodology — test_datacheck_bins.py:482

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 482  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 169. [MEDIUM] methodology — test_datacheck_bins.py:531

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 531  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 170. [MEDIUM] methodology — test_datacheck_protocol.py:1285

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1285  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 171. [MEDIUM] methodology — test_datacheck_protocol.py:1307

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1307  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 172. [MEDIUM] methodology — test_datacheck_protocol.py:1316

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1316  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 173. [MEDIUM] methodology — test_datacheck_protocol.py:1345

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1345  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 174. [MEDIUM] methodology — test_datacheck_protocol.py:1349

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1349  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 175. [MEDIUM] methodology — test_design.py:896

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 896  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 176. [MEDIUM] methodology — test_dose_response.py:7

**File:** `/root/userdata/workspace/lega-attention/tests/test_dose_response.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 177. [MEDIUM] methodology — test_evaluate.py:660

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 660  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 178. [MEDIUM] methodology — test_evaluate.py:706

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 706  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 179. [MEDIUM] methodology — test_evaluate.py:724

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 724  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 180. [MEDIUM] methodology — test_ledger_integrity.py:101

**File:** `/root/userdata/workspace/lega-attention/tests/test_ledger_integrity.py`  
**Line:** 101  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 181. [MEDIUM] methodology — test_nan_checklist.py:277

**File:** `/root/userdata/workspace/lega-attention/tests/test_nan_checklist.py`  
**Line:** 277  
**Description:** softmax without explicit dim parameter: print("  [ok] 排查步骤 2（代码）：NaN 参数定位到具体层 + log(0)/softmax 指引")  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 182. [MEDIUM] methodology — test_ngram.py:350

**File:** `/root/userdata/workspace/lega-attention/tests/test_ngram.py`  
**Line:** 350  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 183. [MEDIUM] methodology — test_ngram.py:378

**File:** `/root/userdata/workspace/lega-attention/tests/test_ngram.py`  
**Line:** 378  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 184. [MEDIUM] methodology — test_ngram.py:389

**File:** `/root/userdata/workspace/lega-attention/tests/test_ngram.py`  
**Line:** 389  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 185. [MEDIUM] methodology — test_pipeline_audit.py:7

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_audit.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 186. [MEDIUM] methodology — test_pipeline_audit.py:1094

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_audit.py`  
**Line:** 1094  
**Description:** softmax without explicit dim parameter: softmax 的 lega 因而实现路径不同。旧实现只在“键存在”时才比较，导致  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 187. [MEDIUM] methodology — test_pipeline_baselines.py:9

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_baselines.py`  
**Line:** 9  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 188. [MEDIUM] methodology — test_pipeline_factorial.py:7

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_factorial.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 189. [MEDIUM] methodology — test_pipeline_pilot.py:5

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_pilot.py`  
**Line:** 5  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 190. [MEDIUM] methodology — test_pipeline_pilot.py:42

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_pilot.py`  
**Line:** 42  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 191. [MEDIUM] methodology — test_pipeline_pilot.py:92

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_pilot.py`  
**Line:** 92  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 192. [MEDIUM] methodology — test_pipeline_ruler.py:7

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_ruler.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 193. [MEDIUM] methodology — test_pipeline_sampling.py:8

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_sampling.py`  
**Line:** 8  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 194. [MEDIUM] methodology — test_plots.py:391

**File:** `/root/userdata/workspace/lega-attention/tests/test_plots.py`  
**Line:** 391  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 195. [MEDIUM] methodology — test_plots.py:430

**File:** `/root/userdata/workspace/lega-attention/tests/test_plots.py`  
**Line:** 430  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 196. [MEDIUM] methodology — test_plots.py:522

**File:** `/root/userdata/workspace/lega-attention/tests/test_plots.py`  
**Line:** 522  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 197. [MEDIUM] methodology — test_plots.py:599

**File:** `/root/userdata/workspace/lega-attention/tests/test_plots.py`  
**Line:** 599  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 198. [MEDIUM] methodology — test_postrun.py:156

**File:** `/root/userdata/workspace/lega-attention/tests/test_postrun.py`  
**Line:** 156  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 199. [MEDIUM] methodology — test_postrun.py:160

**File:** `/root/userdata/workspace/lega-attention/tests/test_postrun.py`  
**Line:** 160  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 200. [MEDIUM] methodology — test_postrun.py:162

**File:** `/root/userdata/workspace/lega-attention/tests/test_postrun.py`  
**Line:** 162  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 201. [MEDIUM] methodology — test_reparameterization.py:7

**File:** `/root/userdata/workspace/lega-attention/tests/test_reparameterization.py`  
**Line:** 7  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 202. [MEDIUM] methodology — test_repro.py:1168

**File:** `/root/userdata/workspace/lega-attention/tests/test_repro.py`  
**Line:** 1168  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 203. [MEDIUM] methodology — test_tuning.py:12

**File:** `/root/userdata/workspace/lega-attention/tests/test_tuning.py`  
**Line:** 12  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 204. [MEDIUM] methodology — test_utils.py:6

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 6  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 205. [MEDIUM] methodology — test_utils.py:510

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 510  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 206. [MEDIUM] methodology — test_utils.py:596

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 596  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 207. [MEDIUM] methodology — test_utils.py:602

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 602  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 208. [MEDIUM] methodology — test_utils.py:605

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 605  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 209. [MEDIUM] methodology — test_utils.py:665

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 665  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 210. [MEDIUM] methodology — test_utils.py:668

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 668  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 211. [MEDIUM] methodology — test_utils.py:671

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 671  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 212. [MEDIUM] methodology — test_utils.py:674

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 674  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 213. [MEDIUM] methodology — test_utils.py:678

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 678  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 214. [MEDIUM] methodology — test_utils.py:683

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 683  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 215. [MEDIUM] methodology — test_utils.py:687

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 687  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 216. [MEDIUM] methodology — test_utils.py:713

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 713  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 217. [MEDIUM] methodology — test_utils.py:715

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 715  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 218. [MEDIUM] methodology — test_utils.py:718

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 718  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 219. [MEDIUM] methodology — test_utils.py:721

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 721  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 220. [MEDIUM] methodology — test_utils.py:723

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 723  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 221. [MEDIUM] methodology — test_utils.py:726

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 726  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 222. [MEDIUM] methodology — test_utils.py:733

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 733  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 223. [MEDIUM] methodology — test_utils.py:838

**File:** `/root/userdata/workspace/lega-attention/tests/test_utils.py`  
**Line:** 838  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 224. [MEDIUM] methodology — reports.py:130

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 130  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 225. [MEDIUM] methodology — reports.py:140

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 140  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 226. [MEDIUM] methodology — reports.py:1037

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 1037  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 227. [MEDIUM] methodology — reports.py:1054

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 1054  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 228. [MEDIUM] methodology — reports.py:1058

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 1058  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 229. [MEDIUM] methodology — reports.py:1066

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 1066  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 230. [MEDIUM] methodology — reports.py:1067

**File:** `/root/userdata/workspace/lega-attention/lega/datacheck/reports.py`  
**Line:** 1067  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 231. [MEDIUM] methodology — conformance.py:329

**File:** `/root/userdata/workspace/lega-attention/lega/design/conformance.py`  
**Line:** 329  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 232. [MEDIUM] methodology — conformance.py:339

**File:** `/root/userdata/workspace/lega-attention/lega/design/conformance.py`  
**Line:** 339  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 233. [MEDIUM] methodology — conformance.py:349

**File:** `/root/userdata/workspace/lega-attention/lega/design/conformance.py`  
**Line:** 349  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 234. [MEDIUM] methodology — conformance.py:353

**File:** `/root/userdata/workspace/lega-attention/lega/design/conformance.py`  
**Line:** 353  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 235. [MEDIUM] methodology — conformance.py:354

**File:** `/root/userdata/workspace/lega-attention/lega/design/conformance.py`  
**Line:** 354  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 236. [MEDIUM] methodology — common.py:1953

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/common.py`  
**Line:** 1953  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 237. [MEDIUM] methodology — common.py:1954

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/common.py`  
**Line:** 1954  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 238. [MEDIUM] methodology — common.py:1956

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/common.py`  
**Line:** 1956  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 239. [MEDIUM] methodology — common.py:1958

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/common.py`  
**Line:** 1958  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 240. [MEDIUM] methodology — datacheck.py:415

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/datacheck.py`  
**Line:** 415  
**Description:** softmax without explicit dim parameter: + "。含集中度项的变体必须走显式 softmax，而其它变体走 SDPA，"  
**Suggestion:** Add explicit dim parameter to softmax for reproducibility  

### 241. [MEDIUM] methodology — train.py:316

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/train.py`  
**Line:** 316  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 242. [MEDIUM] methodology — train.py:536

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/train.py`  
**Line:** 536  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 243. [MEDIUM] methodology — train.py:537

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/train.py`  
**Line:** 537  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 244. [MEDIUM] methodology — train.py:1285

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/train.py`  
**Line:** 1285  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 245. [MEDIUM] methodology — train.py:1286

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/train.py`  
**Line:** 1286  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 246. [MEDIUM] methodology — baselines.py:365

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/baselines.py`  
**Line:** 365  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 247. [MEDIUM] methodology — baselines.py:666

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/baselines.py`  
**Line:** 666  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 248. [MEDIUM] methodology — comparisons.py:2110

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 2110  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 249. [MEDIUM] methodology — comparisons.py:2842

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 2842  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 250. [MEDIUM] methodology — comparisons.py:3151

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 3151  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 251. [MEDIUM] methodology — comparisons.py:3154

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/comparisons.py`  
**Line:** 3154  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 252. [MEDIUM] methodology — factorial.py:45

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 45  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 253. [MEDIUM] methodology — factorial.py:200

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 200  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 254. [MEDIUM] methodology — factorial.py:228

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 228  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 255. [MEDIUM] methodology — factorial.py:654

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 654  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 256. [MEDIUM] methodology — factorial.py:686

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 686  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 257. [MEDIUM] methodology — factorial.py:837

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 837  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 258. [MEDIUM] methodology — factorial.py:1070

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1070  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 259. [MEDIUM] methodology — factorial.py:1269

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1269  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 260. [MEDIUM] methodology — factorial.py:1273

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1273  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 261. [MEDIUM] methodology — factorial.py:1308

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1308  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 262. [MEDIUM] methodology — factorial.py:1319

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1319  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 263. [MEDIUM] methodology — factorial.py:1336

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1336  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 264. [MEDIUM] methodology — factorial.py:1340

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1340  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 265. [MEDIUM] methodology — factorial.py:1372

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/factorial.py`  
**Line:** 1372  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 266. [MEDIUM] methodology — stats.py:673

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/stats.py`  
**Line:** 673  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 267. [MEDIUM] methodology — stats.py:713

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/stats.py`  
**Line:** 713  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 268. [MEDIUM] methodology — stats.py:750

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/eval/stats.py`  
**Line:** 750  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 269. [MEDIUM] methodology — summary.py:52

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/report/summary.py`  
**Line:** 52  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 270. [MEDIUM] methodology — summary.py:2000

**File:** `/root/userdata/workspace/lega-attention/lega/pipeline/report/summary.py`  
**Line:** 2000  
**Description:** Statistical test without effect size reporting  
**Suggestion:** Report effect size (Cohen's d, Hedges' g) alongside p-values  

### 271. [MEDIUM] numerical — ablate.py:1311

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1311  
**Description:** Potential division by zero without protection: out.append([float(v) for v in (sums[li] / counts[li]).tolist()])  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 272. [MEDIUM] numerical — factorial.py:231

**File:** `/root/userdata/workspace/lega-attention/lega/factorial.py`  
**Line:** 231  
**Description:** Potential division by zero without protection: share = f / total  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 273. [MEDIUM] numerical — lengthcalib.py:347

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 347  
**Description:** Potential division by zero without protection: (neg * arr.size + 1.0) / (arr.size + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 274. [MEDIUM] numerical — lengthcalib.py:348

**File:** `/root/userdata/workspace/lega-attention/lega/lengthcalib.py`  
**Line:** 348  
**Description:** Potential division by zero without protection: (pos * arr.size + 1.0) / (arr.size + 1.0),  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 275. [MEDIUM] numerical — lengthppl.py:322

**File:** `/root/userdata/workspace/lega-attention/lega/lengthppl.py`  
**Line:** 322  
**Description:** Potential division by zero without protection: (np.sum(np.abs(centered) >= abs(float(observed))) + 1.0) / (arr.size + 1.0)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 276. [MEDIUM] numerical — positional.py:163

**File:** `/root/userdata/workspace/lega-attention/lega/positional.py`  
**Line:** 163  
**Description:** Potential division by zero without protection: mean_nll = total_nll / total_valid  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 277. [MEDIUM] numerical — uncertainty.py:54

**File:** `/root/userdata/workspace/lega-attention/lega/uncertainty.py`  
**Line:** 54  
**Description:** Potential division by zero without protection: share = float(value / total)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 278. [MEDIUM] numerical — utils.py:1150

**File:** `/root/userdata/workspace/lega-attention/lega/utils.py`  
**Line:** 1150  
**Description:** Potential division by zero without protection: y = ratio / (1.0 + ratio)  
**Suggestion:** Add epsilon guard: max(denominator, 1e-8) or check denominator > 0  

### 279. [MEDIUM] security — ablate.py:1032

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1032  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 280. [MEDIUM] security — ablate.py:1172

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1172  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 281. [MEDIUM] security — ablate.py:1272

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1272  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 282. [MEDIUM] security — ablate.py:1444

**File:** `/root/userdata/workspace/lega-attention/lega/ablate.py`  
**Line:** 1444  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 283. [MEDIUM] security — attention.py:609

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 609  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 284. [MEDIUM] security — attention.py:794

**File:** `/root/userdata/workspace/lega-attention/lega/attention.py`  
**Line:** 794  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 285. [MEDIUM] security — evaluate.py:115

**File:** `/root/userdata/workspace/lega-attention/lega/evaluate.py`  
**Line:** 115  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 286. [MEDIUM] security — latency.py:606

**File:** `/root/userdata/workspace/lega-attention/lega/latency.py`  
**Line:** 606  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 287. [MEDIUM] security — model.py:833

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 833  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 288. [MEDIUM] security — model.py:1184

**File:** `/root/userdata/workspace/lega-attention/lega/model.py`  
**Line:** 1184  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 289. [MEDIUM] security — output_ablation.py:260

**File:** `/root/userdata/workspace/lega-attention/lega/output_ablation.py`  
**Line:** 260  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 290. [MEDIUM] security — sanity.py:101

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 101  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 291. [MEDIUM] security — sanity.py:647

**File:** `/root/userdata/workspace/lega-attention/lega/sanity.py`  
**Line:** 647  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 292. [MEDIUM] security — train.py:158

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 158  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 293. [MEDIUM] security — train.py:831

**File:** `/root/userdata/workspace/lega-attention/lega/train.py`  
**Line:** 831  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 294. [MEDIUM] security — test_analysis.py:45

**File:** `/root/userdata/workspace/lega-attention/tests/test_analysis.py`  
**Line:** 45  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 295. [MEDIUM] security — test_analysis.py:105

**File:** `/root/userdata/workspace/lega-attention/tests/test_analysis.py`  
**Line:** 105  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 296. [MEDIUM] security — test_attention.py:237

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 237  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 297. [MEDIUM] security — test_attention.py:302

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 302  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 298. [MEDIUM] security — test_attention.py:369

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 369  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 299. [MEDIUM] security — test_attention.py:405

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 405  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 300. [MEDIUM] security — test_attention.py:406

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 406  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 301. [MEDIUM] security — test_attention.py:430

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 430  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 302. [MEDIUM] security — test_attention.py:562

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 562  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 303. [MEDIUM] security — test_attention.py:563

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 563  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 304. [MEDIUM] security — test_attention.py:564

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 564  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 305. [MEDIUM] security — test_attention.py:669

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 669  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 306. [MEDIUM] security — test_attention.py:670

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 670  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 307. [MEDIUM] security — test_attention.py:723

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 723  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 308. [MEDIUM] security — test_evaluate.py:43

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 43  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 309. [MEDIUM] security — test_evaluate.py:115

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 115  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 310. [MEDIUM] security — test_evaluate.py:354

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 354  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 311. [MEDIUM] security — test_evaluate.py:477

**File:** `/root/userdata/workspace/lega-attention/tests/test_evaluate.py`  
**Line:** 477  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 312. [MEDIUM] security — test_latency.py:64

**File:** `/root/userdata/workspace/lega-attention/tests/test_latency.py`  
**Line:** 64  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 313. [MEDIUM] security — test_latency.py:86

**File:** `/root/userdata/workspace/lega-attention/tests/test_latency.py`  
**Line:** 86  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 314. [MEDIUM] security — test_latency.py:196

**File:** `/root/userdata/workspace/lega-attention/tests/test_latency.py`  
**Line:** 196  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 315. [MEDIUM] security — test_lengthcalib.py:133

**File:** `/root/userdata/workspace/lega-attention/tests/test_lengthcalib.py`  
**Line:** 133  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 316. [MEDIUM] security — test_lengthppl.py:69

**File:** `/root/userdata/workspace/lega-attention/tests/test_lengthppl.py`  
**Line:** 69  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 317. [MEDIUM] security — test_lengthppl.py:110

**File:** `/root/userdata/workspace/lega-attention/tests/test_lengthppl.py`  
**Line:** 110  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 318. [MEDIUM] security — test_model.py:117

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 117  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 319. [MEDIUM] security — test_model.py:138

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 138  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 320. [MEDIUM] security — test_model.py:179

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 179  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 321. [MEDIUM] security — test_model.py:233

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 233  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 322. [MEDIUM] security — test_model.py:243

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 243  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 323. [MEDIUM] security — test_model.py:277

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 277  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 324. [MEDIUM] security — test_model.py:316

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 316  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 325. [MEDIUM] security — test_model.py:469

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 469  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 326. [MEDIUM] security — test_model.py:672

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 672  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 327. [MEDIUM] security — test_model.py:682

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 682  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 328. [MEDIUM] security — test_nested.py:253

**File:** `/root/userdata/workspace/lega-attention/tests/test_nested.py`  
**Line:** 253  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 329. [MEDIUM] security — test_output_ablation.py:23

**File:** `/root/userdata/workspace/lega-attention/tests/test_output_ablation.py`  
**Line:** 23  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 330. [MEDIUM] security — test_ruler.py:281

**File:** `/root/userdata/workspace/lega-attention/tests/test_ruler.py`  
**Line:** 281  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 331. [MEDIUM] security — test_ruler.py:328

**File:** `/root/userdata/workspace/lega-attention/tests/test_ruler.py`  
**Line:** 328  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 332. [MEDIUM] security — test_ruler.py:398

**File:** `/root/userdata/workspace/lega-attention/tests/test_ruler.py`  
**Line:** 398  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 333. [MEDIUM] security — test_ruler.py:642

**File:** `/root/userdata/workspace/lega-attention/tests/test_ruler.py`  
**Line:** 642  
**Description:** eval/exec usage found - potential security and reproducibility risk  
**Suggestion:** Replace eval/exec with explicit code where possible  

### 334. [LOW] maintenance — analysis.py:1330

**File:** `/root/userdata/workspace/lega-attention/lega/analysis.py`  
**Line:** 1330  
**Description:** Unresolved marker: # BUG FIX: mask must cover all records (length n_records), not just  
**Suggestion:** Address or document this known issue  

### 335. [LOW] reproducibility — test_datacheck_exact_ngram.py:19

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_exact_ngram.py`  
**Line:** 19  
**Description:** Random operation without visible seed setting  
**Suggestion:** Ensure random seed is set for reproducibility in experiments  

### 336. [LOW] robustness — test_artifacts.py:359

**File:** `/root/userdata/workspace/lega-attention/tests/test_artifacts.py`  
**Line:** 359  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 337. [LOW] robustness — test_artifacts.py:387

**File:** `/root/userdata/workspace/lega-attention/tests/test_artifacts.py`  
**Line:** 387  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 338. [LOW] robustness — test_attention.py:69

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 69  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 339. [LOW] robustness — test_attention.py:380

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 380  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 340. [LOW] robustness — test_attention.py:630

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 630  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 341. [LOW] robustness — test_attention.py:631

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 631  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 342. [LOW] robustness — test_attention.py:634

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 634  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 343. [LOW] robustness — test_attention.py:657

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 657  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 344. [LOW] robustness — test_attention.py:674

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 674  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 345. [LOW] robustness — test_attention.py:684

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 684  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 346. [LOW] robustness — test_attention.py:686

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 686  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 347. [LOW] robustness — test_attention.py:713

**File:** `/root/userdata/workspace/lega-attention/tests/test_attention.py`  
**Line:** 713  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 348. [LOW] robustness — test_badcase.py:1768

**File:** `/root/userdata/workspace/lega-attention/tests/test_badcase.py`  
**Line:** 1768  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 349. [LOW] robustness — test_controlled_dimension.py:50

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 50  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 350. [LOW] robustness — test_controlled_dimension.py:63

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 63  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 351. [LOW] robustness — test_controlled_dimension.py:111

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 111  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 352. [LOW] robustness — test_controlled_dimension.py:166

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 166  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 353. [LOW] robustness — test_controlled_dimension.py:167

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 167  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 354. [LOW] robustness — test_controlled_dimension.py:177

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 177  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 355. [LOW] robustness — test_controlled_dimension.py:182

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 182  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 356. [LOW] robustness — test_controlled_dimension.py:183

**File:** `/root/userdata/workspace/lega-attention/tests/test_controlled_dimension.py`  
**Line:** 183  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 357. [LOW] robustness — test_datacheck_bins.py:113

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 113  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 358. [LOW] robustness — test_datacheck_bins.py:211

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 211  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 359. [LOW] robustness — test_datacheck_bins.py:213

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 213  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 360. [LOW] robustness — test_datacheck_bins.py:214

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_bins.py`  
**Line:** 214  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 361. [LOW] robustness — test_datacheck_protocol.py:1236

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1236  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 362. [LOW] robustness — test_datacheck_protocol.py:1445

**File:** `/root/userdata/workspace/lega-attention/tests/test_datacheck_protocol.py`  
**Line:** 1445  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 363. [LOW] robustness — test_design.py:222

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 222  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 364. [LOW] robustness — test_design.py:223

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 223  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 365. [LOW] robustness — test_design.py:281

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 281  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 366. [LOW] robustness — test_design.py:282

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 282  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 367. [LOW] robustness — test_design.py:283

**File:** `/root/userdata/workspace/lega-attention/tests/test_design.py`  
**Line:** 283  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 368. [LOW] robustness — test_discovery.py:84

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 84  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 369. [LOW] robustness — test_discovery.py:107

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 107  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 370. [LOW] robustness — test_discovery.py:110

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 110  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 371. [LOW] robustness — test_discovery.py:209

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 209  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 372. [LOW] robustness — test_discovery.py:213

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 213  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 373. [LOW] robustness — test_discovery.py:222

**File:** `/root/userdata/workspace/lega-attention/tests/test_discovery.py`  
**Line:** 222  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 374. [LOW] robustness — test_doc_strata.py:140

**File:** `/root/userdata/workspace/lega-attention/tests/test_doc_strata.py`  
**Line:** 140  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 375. [LOW] robustness — test_early_stop.py:120

**File:** `/root/userdata/workspace/lega-attention/tests/test_early_stop.py`  
**Line:** 120  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 376. [LOW] robustness — test_early_stop.py:121

**File:** `/root/userdata/workspace/lega-attention/tests/test_early_stop.py`  
**Line:** 121  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 377. [LOW] robustness — test_early_stop.py:122

**File:** `/root/userdata/workspace/lega-attention/tests/test_early_stop.py`  
**Line:** 122  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 378. [LOW] robustness — test_early_stop.py:295

**File:** `/root/userdata/workspace/lega-attention/tests/test_early_stop.py`  
**Line:** 295  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 379. [LOW] robustness — test_experiment.py:103

**File:** `/root/userdata/workspace/lega-attention/tests/test_experiment.py`  
**Line:** 103  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 380. [LOW] robustness — test_length_effect.py:787

**File:** `/root/userdata/workspace/lega-attention/tests/test_length_effect.py`  
**Line:** 787  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 381. [LOW] robustness — test_length_effect.py:806

**File:** `/root/userdata/workspace/lega-attention/tests/test_length_effect.py`  
**Line:** 806  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 382. [LOW] robustness — test_length_effect.py:807

**File:** `/root/userdata/workspace/lega-attention/tests/test_length_effect.py`  
**Line:** 807  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 383. [LOW] robustness — test_model.py:237

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 237  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 384. [LOW] robustness — test_model.py:261

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 261  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 385. [LOW] robustness — test_model.py:301

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 301  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 386. [LOW] robustness — test_model.py:303

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 303  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 387. [LOW] robustness — test_model.py:306

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 306  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 388. [LOW] robustness — test_model.py:321

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 321  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 389. [LOW] robustness — test_model.py:475

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 475  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 390. [LOW] robustness — test_model.py:476

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 476  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 391. [LOW] robustness — test_model.py:687

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 687  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 392. [LOW] robustness — test_model.py:847

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 847  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 393. [LOW] robustness — test_model.py:851

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 851  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 394. [LOW] robustness — test_model.py:915

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 915  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 395. [LOW] robustness — test_model.py:917

**File:** `/root/userdata/workspace/lega-attention/tests/test_model.py`  
**Line:** 917  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 396. [LOW] robustness — test_multiverse.py:82

**File:** `/root/userdata/workspace/lega-attention/tests/test_multiverse.py`  
**Line:** 82  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 397. [LOW] robustness — test_multiverse.py:83

**File:** `/root/userdata/workspace/lega-attention/tests/test_multiverse.py`  
**Line:** 83  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 398. [LOW] robustness — test_nan_checklist.py:608

**File:** `/root/userdata/workspace/lega-attention/tests/test_nan_checklist.py`  
**Line:** 608  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 399. [LOW] robustness — test_ngram.py:128

**File:** `/root/userdata/workspace/lega-attention/tests/test_ngram.py`  
**Line:** 128  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 400. [LOW] robustness — test_pipeline_baselines.py:361

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_baselines.py`  
**Line:** 361  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 401. [LOW] robustness — test_pipeline_baselines.py:453

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_baselines.py`  
**Line:** 453  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 402. [LOW] robustness — test_pipeline_baselines.py:832

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_baselines.py`  
**Line:** 832  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 403. [LOW] robustness — test_pipeline_report.py:2212

**File:** `/root/userdata/workspace/lega-attention/tests/test_pipeline_report.py`  
**Line:** 2212  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 404. [LOW] robustness — test_probe.py:188

**File:** `/root/userdata/workspace/lega-attention/tests/test_probe.py`  
**Line:** 188  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 405. [LOW] robustness — test_repo_hygiene.py:89

**File:** `/root/userdata/workspace/lega-attention/tests/test_repo_hygiene.py`  
**Line:** 89  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 406. [LOW] robustness — test_repo_hygiene.py:109

**File:** `/root/userdata/workspace/lega-attention/tests/test_repo_hygiene.py`  
**Line:** 109  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 407. [LOW] robustness — test_repro.py:1816

**File:** `/root/userdata/workspace/lega-attention/tests/test_repro.py`  
**Line:** 1816  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 408. [LOW] robustness — test_sanity.py:140

**File:** `/root/userdata/workspace/lega-attention/tests/test_sanity.py`  
**Line:** 140  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 409. [LOW] robustness — test_sanity.py:141

**File:** `/root/userdata/workspace/lega-attention/tests/test_sanity.py`  
**Line:** 141  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

### 410. [LOW] robustness — test_sanity.py:167

**File:** `/root/userdata/workspace/lega-attention/tests/test_sanity.py`  
**Line:** 167  
**Description:** assert used for shape/size validation - disabled with -O flag  
**Suggestion:** Use explicit if/raise for runtime validation: if x.shape != expected: raise ValueError(...)  

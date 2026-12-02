# Code Review Report - lega-attention

**Time:** 2026-12-02 20:11 CST
**Reviewer:** AST-based deep analysis (false-positive filtered)

## Summary

| Category | Count |
|---|---|
| Real bugs / numerical issues | 245 |
| Methodology concerns | 0 |
| Code quality (low) | 0 |
| **Total actionable** | **245** |

## Bugs Found

### 1. 🟡 [MEDIUM] python-bug

**File:** `lega/ablate.py:2008`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 2. 🟡 [MEDIUM] python-bug

**File:** `lega/ablate.py:2008`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 3. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:122`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 4. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:1194`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 5. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:1196`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 6. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:794`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 7. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:796`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 8. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:814`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 9. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:1311`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 10. 🟡 [MEDIUM] python-bug

**File:** `lega/badcase.py:816`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 11. 🟡 [MEDIUM] python-bug

**File:** `lega/curves.py:857`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 12. 🟡 [MEDIUM] python-bug

**File:** `lega/data.py:184`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 13. 🟡 [MEDIUM] python-bug

**File:** `lega/data.py:1222`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 14. 🟡 [MEDIUM] python-bug

**File:** `lega/equivalence.py:654`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 15. 🟡 [MEDIUM] python-bug

**File:** `lega/equivalence.py:802`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 16. 🟡 [MEDIUM] python-bug

**File:** `lega/equivalence.py:821`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 17. 🟡 [MEDIUM] python-bug

**File:** `lega/equivalence.py:854`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 18. 🟡 [MEDIUM] python-bug

**File:** `lega/equivalence.py:859`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 19. 🟡 [MEDIUM] python-bug

**File:** `lega/evaluate.py:1174`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 20. 🟡 [MEDIUM] python-bug

**File:** `lega/evaluate.py:1203`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 21. 🟡 [MEDIUM] python-bug

**File:** `lega/evaluate.py:103`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 22. 🟡 [MEDIUM] python-bug

**File:** `lega/evaluate.py:779`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 23. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:344`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 24. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:182`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 25. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:286`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 26. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:381`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 27. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:385`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 28. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:388`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 29. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:393`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 30. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:404`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 31. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:425`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 32. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:443`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 33. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:214`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 34. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:228`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 35. 🟡 [MEDIUM] python-bug

**File:** `lega/experiment.py:383`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 36. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:277`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 37. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:280`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 38. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:664`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 39. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:668`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 40. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:596`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 41. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:666`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 42. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:670`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 43. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:283`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 44. 🟡 [MEDIUM] python-bug

**File:** `lega/missingness.py:283`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 45. 🟡 [MEDIUM] python-bug

**File:** `lega/multiverse.py:200`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 46. 🟡 [MEDIUM] python-bug

**File:** `lega/multiverse.py:258`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 47. 🟡 [MEDIUM] python-bug

**File:** `lega/multiverse.py:309`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 48. 🟡 [MEDIUM] python-bug

**File:** `lega/multiverse.py:226`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 49. 🟡 [MEDIUM] python-bug

**File:** `lega/ngram.py:778`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 50. 🟡 [MEDIUM] python-bug

**File:** `lega/postrun.py:203`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 51. 🟡 [MEDIUM] python-bug

**File:** `lega/postrun.py:215`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 52. 🟡 [MEDIUM] python-bug

**File:** `lega/preflight.py:194`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 53. 🟡 [MEDIUM] python-bug

**File:** `lega/preflight.py:170`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 54. 🟡 [MEDIUM] python-bug

**File:** `lega/preflight.py:186`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 55. 🟡 [MEDIUM] python-bug

**File:** `lega/preflight.py:248`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 56. 🟡 [MEDIUM] python-bug

**File:** `lega/reparameterization.py:444`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 57. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:281`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 58. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:294`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 59. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1230`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 60. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1666`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 61. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:297`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 62. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1125`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 63. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1125`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 64. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1142`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 65. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1185`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 66. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1237`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 67. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1238`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 68. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1254`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 69. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1553`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 70. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1570`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 71. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1572`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 72. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1574`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 73. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1576`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 74. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1642`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 75. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1652`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 76. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1672`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 77. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:2040`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 78. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:2043`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 79. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1108`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 80. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1115`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 81. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1518`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 82. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1583`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 83. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1585`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 84. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1656`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 85. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1960`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 86. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:244`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 87. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:246`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 88. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1963`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 89. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1975`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 90. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1981`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 91. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1054`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 92. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1902`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 93. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1903`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 94. 🟡 [MEDIUM] python-bug

**File:** `lega/repro.py:1999`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 95. 🟡 [MEDIUM] python-bug

**File:** `lega/ruler.py:1425`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 96. 🟡 [MEDIUM] python-bug

**File:** `lega/sanity.py:670`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 97. 🟡 [MEDIUM] python-bug

**File:** `lega/testreuse.py:103`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 98. 🟡 [MEDIUM] python-bug

**File:** `lega/testreuse.py:175`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 99. 🟡 [MEDIUM] python-bug

**File:** `lega/testreuse.py:183`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 100. 🟡 [MEDIUM] python-bug

**File:** `lega/testreuse.py:203`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 101. 🟡 [MEDIUM] python-bug

**File:** `lega/testreuse.py:205`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 102. 🟡 [MEDIUM] python-bug

**File:** `lega/train.py:1425`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 103. 🟡 [MEDIUM] python-bug

**File:** `lega/train.py:1437`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 104. 🟡 [MEDIUM] python-bug

**File:** `lega/tuning.py:839`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 105. 🟡 [MEDIUM] python-bug

**File:** `lega/tuning.py:465`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 106. 🟡 [MEDIUM] python-bug

**File:** `lega/tuning.py:334`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 107. 🟡 [MEDIUM] python-bug

**File:** `lega/datacheck/reports.py:440`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 108. 🟡 [MEDIUM] python-bug

**File:** `lega/datacheck/reports.py:667`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 109. 🟡 [MEDIUM] python-bug

**File:** `lega/datacheck/reports.py:693`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 110. 🟡 [MEDIUM] python-bug

**File:** `lega/datacheck/reports.py:449`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 111. 🟡 [MEDIUM] python-bug

**File:** `lega/datacheck/reports.py:686`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 112. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:212`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 113. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:300`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 114. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:410`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 115. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:552`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 116. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:576`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 117. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:600`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 118. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:665`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 119. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:302`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 120. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:565`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 121. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:588`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 122. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:608`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 123. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:667`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 124. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:676`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 125. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:681`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 126. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:690`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 127. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:698`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 128. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:777`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 129. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1401`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 130. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:726`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 131. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:744`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 132. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1415`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 133. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1423`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 134. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1446`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 135. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1475`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 136. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1428`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 137. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1457`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 138. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1480`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 139. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1546`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 140. 🟡 [MEDIUM] python-bug

**File:** `lega/design/conformance.py:1548`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 141. 🟡 [MEDIUM] python-bug

**File:** `lega/design/planning.py:2064`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 142. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:158`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 143. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:167`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 144. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:255`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 145. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:257`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 146. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:259`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 147. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:169`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 148. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:179`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 149. 🟡 [MEDIUM] python-bug

**File:** `lega/design/preparation.py:203`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 150. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:399`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 151. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:491`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 152. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:493`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 153. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:558`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 154. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:1207`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 155. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:2614`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 156. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:1030`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 157. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:2477`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 158. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:2616`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 159. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:2618`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 160. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/common.py:1225`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 161. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/train.py:18`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 162. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/train.py:611`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 163. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/train.py:617`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 164. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:500`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 165. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:1212`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 166. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:1218`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 167. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:1161`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 168. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:844`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 169. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:1155`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 170. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/baselines.py:1157`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 171. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:2038`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 172. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:2940`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 173. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:2956`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 174. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:688`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 175. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:988`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 176. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:990`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 177. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1523`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 178. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1919`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 179. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1921`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 180. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:2654`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 181. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:3128`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 182. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:3129`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 183. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:179`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 184. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:410`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 185. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1610`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 186. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1925`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 187. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:1926`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 188. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/comparisons.py:2784`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 189. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1834`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 190. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2056`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 191. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2119`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 192. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1128`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 193. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1485`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 194. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2224`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 195. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2235`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 196. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2263`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 197. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2288`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 198. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2392`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 199. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2036`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 200. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2360`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 201. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:513`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 202. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:984`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 203. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1185`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 204. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:2351`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 205. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:822`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 206. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:822`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 207. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1039`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 208. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1040`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 209. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1041`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 210. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1042`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 211. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1197`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 212. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:962`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 213. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/factorial.py:1931`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 214. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/quality.py:360`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 215. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/quality.py:362`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 216. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/quality.py:364`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 217. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/quality.py:391`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 218. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/quality.py:504`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 219. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/windows.py:385`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 220. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/eval/windows.py:378`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 221. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:2321`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 222. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1413`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 223. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1415`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 224. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1607`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 225. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1682`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 226. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1716`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 227. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1742`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 228. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:677`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 229. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:705`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 230. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/sections.py:1678`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 231. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:225`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 232. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:251`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 233. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:850`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 234. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1431`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 235. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1463`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 236. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1411`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 237. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1449`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 238. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1481`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 239. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1785`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 240. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1790`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 241. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1986`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 242. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1999`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 243. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:2004`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 244. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/summary.py:1997`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---

### 245. 🟡 [MEDIUM] python-bug

**File:** `lega/pipeline/report/tables.py:43`

**Issue:** Using 'is' for value comparison instead of '==' - may fail for cached integers

**Suggested fix:** Use == for value comparison, 'is' only for None/identity checks

---


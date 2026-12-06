#!/usr/bin/env python3
"""Comprehensive code review for lega-attention (2026-12-06 19:00)."""

import ast
import os
import re
import json
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).parent
CORE_PKG = REPO_ROOT / "lega"
REPORT_PATH = REPO_ROOT / "reviews" / "CODE_REVIEW_2026-12-06_1900.md"

findings = []

# ── 1. AST-based static analysis ──────────────────────────────────────
class BugFinder(ast.NodeVisitor):
    """Detect common bug patterns in Python AST."""

    def __init__(self, filepath):
        self.filepath = filepath
        self.in_except = False
        self.func_stack = []

    def visit_ExceptHandler(self, node):
        if node.type is None:
            findings.append({
                "file": str(self.filepath.relative_to(REPO_ROOT)),
                "line": node.lineno,
                "severity": "warning",
                "category": "bare-except",
                "message": "Bare except clause catches all exceptions including SystemExit/KeyboardInterrupt. Use 'except Exception:' instead."
            })
        old = self.in_except
        self.in_except = True
        self.generic_visit(node)
        self.in_except = old

    def visit_FunctionDef(self, node):
        self.func_stack.append(node.name)
        # Check for mutable default arguments
        for default in node.args.defaults + node.args.kw_defaults:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                findings.append({
                    "file": str(self.filepath.relative_to(REPO_ROOT)),
                    "line": default.lineno,
                    "severity": "warning",
                    "category": "mutable-default",
                    "message": f"Mutable default argument in '{node.name}'. Mutable defaults are shared across calls; use None and create inside function."
                })
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_Compare(self, node):
        # Check for `x == None` instead of `x is None`
        for op, comparator in zip(node.ops, node.comparators):
            if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comparator, ast.Constant) and comparator.value is None:
                findings.append({
                    "file": str(self.filepath.relative_to(REPO_ROOT)),
                    "line": node.lineno,
                    "severity": "info",
                    "category": "none-comparison",
                    "message": "Use 'is None' / 'is not None' instead of '== None' / '!= None'."
                })
        self.generic_visit(node)

    def visit_Assert(self, node):
        # Check for assert with tuple (common bug: assert (x, "msg") always passes)
        if isinstance(node.test, ast.Tuple) and len(node.test.elts) >= 2:
            findings.append({
                "file": str(self.filepath.relative_to(REPO_ROOT)),
                "line": node.lineno,
                "severity": "error",
                "category": "assert-tuple",
                "message": "assert with tuple always passes (non-empty tuple is truthy). Likely meant 'assert condition, message'."
            })
        self.generic_visit(node)

    def visit_Call(self, node):
        # Check for torch.no_grad used as function instead of context manager
        if isinstance(node.func, ast.Attribute):
            if node.func.attr == "no_grad" and not any(
                isinstance(p, ast.With) for p in getattr(node, '_parents', [])
            ):
                pass  # Would need parent tracking for accurate detection
        self.generic_visit(node)


# ── 2. Pattern-based text analysis ────────────────────────────────────
def check_text_patterns(filepath, source):
    """Check for common code issues via regex patterns."""
    lines = source.split('\n')
    for i, line in enumerate(lines, 1):
        stripped = line.strip()

        # Division by zero risk
        if re.search(r'/ (len\(|\.size\(|\.shape\[)', stripped) and 'max(' not in stripped:
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "warning",
                "category": "division-by-zero",
                "message": f"Potential division by zero: '{stripped[:80]}'. Consider adding a guard or using max(denominator, 1)."
            })

        # Hardcoded seed without config option
        if re.search(r'(torch\.manual_seed|random\.seed|np\.random\.seed)\(\d+\)', stripped):
            if 'config' not in stripped.lower() and 'args' not in stripped.lower():
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": i,
                    "severity": "info",
                    "category": "hardcoded-seed",
                    "message": "Hardcoded random seed. Consider making it configurable via command-line argument."
                })

        # .item() in hot loop (performance)
        if '.item()' in stripped and ('for ' in lines[max(0,i-3):i][-1] if i > 1 else False):
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "info",
                "category": "item-in-loop",
                "message": ".item() call inside or near a loop may cause GPU-CPU sync overhead. Consider vectorized operations."
            })

        # Missing .detach() before .numpy()
        if '.numpy()' in stripped and '.detach()' not in stripped:
            if 'requires_grad' not in stripped and 'with torch.no_grad' not in stripped:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": i,
                    "severity": "warning",
                    "category": "numpy-no-detach",
                    "message": ".numpy() called without .detach(). This will fail if tensor requires grad. Use .detach().numpy()."
                })

        # TODO/FIXME/HACK markers
        if re.search(r'#\s*(TODO|FIXME|HACK|XXX)\b', stripped, re.IGNORECASE):
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "info",
                "category": "todo-marker",
                "message": f"Unresolved marker: '{stripped[:80]}'"
            })

        # Softmax without dim specification
        if re.search(r'torch\.softmax\([^,)]+\)', stripped) and 'dim=' not in stripped:
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "warning",
                "category": "softmax-no-dim",
                "message": "torch.softmax called without explicit dim argument. Default dim=-1 may not be correct for all cases."
            })

        # In-place operation on gradient-requiring tensor
        if re.search(r'\.add_\(|\.mul_\(|\.sub_\(|\.div_\(', stripped):
            findings.append({
                "file": str(filepath.relative_to(REPO_ROOT)),
                "line": i,
                "severity": "info",
                "category": "inplace-op",
                "message": "In-place operation detected. May cause issues with autograd if tensor is used in multiple computations."
            })


# ── 3. Research methodology checks ───────────────────────────────────
def check_methodology(filepath, source):
    """Check for research methodology issues in scientific code."""
    content_lower = source.lower()

    # Check for data leakage risks
    if 'train' in content_lower and 'test' in content_lower:
        if 'shuffle' in content_lower and 'split' in content_lower:
            if 'seed' not in content_lower:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "data-leakage-risk",
                    "message": "Train/test split with shuffle but no fixed seed detected. Results may not be reproducible."
                })

    # Check for missing gradient disabling during evaluation
    if 'eval' in content_lower or 'test' in content_lower:
        if 'model.eval()' in source or 'model(mode=' in source:
            if 'torch.no_grad()' not in source and 'torch.inference_mode()' not in source:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "warning",
                    "category": "eval-without-nograd",
                    "message": "Model set to eval mode but no torch.no_grad()/inference_mode() found. Gradients computed during evaluation waste memory and compute."
                })

    # Check for potential numerical instability
    if 'log' in content_lower and 'softmax' in content_lower:
        if 'log_softmax' not in source and 'log(softmax' not in source.replace(' ', ''):
            if 'log' in source and 'softmax' in source:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "info",
                    "category": "numerical-stability",
                    "message": "Separate log and softmax operations detected. Consider using F.log_softmax for better numerical stability."
                })

    # Check for attention score computation issues
    if 'attention' in filepath.stem.lower():
        # Look for missing scaling factor
        if 'sqrt' not in content_lower and 'scale' not in content_lower and 'd_k' not in content_lower:
            if 'matmul' in content_lower or '@' in source:
                if 'q' in content_lower and 'k' in content_lower:
                    findings.append({
                        "file": str(filepath.relative_to(REPO_ROOT)),
                        "line": 0,
                        "severity": "warning",
                        "category": "attention-no-scale",
                        "message": "Attention computation without sqrt(d_k) scaling. This is a common bug in transformer implementations."
                    })

        # Check for causal mask
        if 'causal' in content_lower or 'mask' in content_lower:
            if 'triu' not in source and 'tril' not in source and 'mask' not in source:
                findings.append({
                    "file": str(filepath.relative_to(REPO_ROOT)),
                    "line": 0,
                    "severity": "info",
                    "category": "causal-mask-check",
                    "message": "Causal masking mentioned but no triu/tril mask implementation found. Verify masking is correctly applied."
                })


# ── 4. Run analysis ──────────────────────────────────────────────────
def analyze_file(filepath):
    """Run all checks on a single file."""
    try:
        source = filepath.read_text(encoding='utf-8')
    except Exception as e:
        findings.append({
            "file": str(filepath.relative_to(REPO_ROOT)),
            "line": 0,
            "severity": "error",
            "category": "read-error",
            "message": f"Could not read file: {e}"
        })
        return

    # AST analysis
    try:
        tree = ast.parse(source)
        finder = BugFinder(filepath)
        finder.visit(tree)
    except SyntaxError as e:
        findings.append({
            "file": str(filepath.relative_to(REPO_ROOT)),
            "line": e.lineno or 0,
            "severity": "error",
            "category": "syntax-error",
            "message": f"Syntax error: {e.msg}"
        })

    # Pattern analysis
    check_text_patterns(filepath, source)

    # Methodology analysis
    check_methodology(filepath, source)


def main():
    # Collect all Python files
    py_files = list(CORE_PKG.rglob("*.py"))
    # Also check top-level scripts
    py_files += list(REPO_ROOT.glob("*.py"))
    # Exclude review scripts
    py_files = [f for f in py_files if 'review_' not in f.name and '__pycache__' not in str(f)]

    print(f"Analyzing {len(py_files)} Python files...")
    for f in sorted(py_files):
        analyze_file(f)

    # Sort findings by severity
    severity_order = {"error": 0, "warning": 1, "info": 2}
    findings.sort(key=lambda x: (severity_order.get(x["severity"], 3), x["file"], x["line"]))

    # Generate report
    errors = [f for f in findings if f["severity"] == "error"]
    warnings = [f for f in findings if f["severity"] == "warning"]
    infos = [f for f in findings if f["severity"] == "info"]

    report_lines = [
        "# Code Review Report — lega-attention",
        "",
        f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Reviewer**: Automated Code Review Agent",
        f"**Scope**: Full repository analysis (lega/ package + top-level scripts)",
        "",
        "## Summary",
        "",
        f"| Severity | Count |",
        f"|----------|-------|",
        f"| Error    | {len(errors)}     |",
        f"| Warning  | {len(warnings)}     |",
        f"| Info     | {len(infos)}     |",
        f"| **Total**| **{len(findings)}** |",
        "",
    ]

    if errors:
        report_lines.append("## Errors (Must Fix)")
        report_lines.append("")
        for f in errors:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"**Severity**: {f['severity']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if warnings:
        report_lines.append("## Warnings (Should Fix)")
        report_lines.append("")
        for f in warnings:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"**Severity**: {f['severity']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if infos:
        report_lines.append("## Info (Suggestions)")
        report_lines.append("")
        for f in infos:
            report_lines.append(f"### [{f['category']}] {f['file']}:{f['line']}")
            report_lines.append(f"**Severity**: {f['severity']}")
            report_lines.append(f"")
            report_lines.append(f"{f['message']}")
            report_lines.append("")

    if not findings:
        report_lines.append("## Result")
        report_lines.append("")
        report_lines.append("No issues found. The codebase appears clean.")
        report_lines.append("")

    # Write report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_content = '\n'.join(report_lines)
    REPORT_PATH.write_text(report_content, encoding='utf-8')
    print(f"\nReport written to {REPORT_PATH}")
    print(f"Total findings: {len(findings)} (errors={len(errors)}, warnings={len(warnings)}, infos={len(infos)})")

    # Also write JSON
    json_path = REPO_ROOT / "reviews" / "CODE_REVIEW_2026-12-06_1900.json"
    json_path.write_text(json.dumps({
        "date": datetime.now().isoformat(),
        "repo": "lega-attention",
        "findings": findings,
        "summary": {"errors": len(errors), "warnings": len(warnings), "infos": len(infos)}
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    return findings


if __name__ == "__main__":
    main()

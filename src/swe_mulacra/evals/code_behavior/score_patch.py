"""Generic patch similarity scoring for code tasks.

Compares a candidate patch against a ground-truth patch using three metrics:

- line_jaccard:  Jaccard similarity on normalized added lines (intersection / union)
- line_recall:   fraction of ground-truth added lines present in candidate
- file_recall:   fraction of ground-truth modified files also modified by candidate
- composite:     mean of the three above
"""
from __future__ import annotations

from pathlib import Path


def _added_lines(diff_text: str) -> frozenset[str]:
    lines: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            stripped = line[1:].strip()
            if stripped:
                lines.add(stripped)
    return frozenset(lines)


def _modified_files(diff_text: str) -> frozenset[str]:
    files: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 3:
                path = parts[2]  # a/path/to/file
                if path.startswith("a/"):
                    path = path[2:]
                files.add(path)
    return frozenset(files)


def compare_patches(gt_diff_path: Path, cand_diff_path: Path) -> dict:
    gt_text = Path(gt_diff_path).read_text(encoding="utf-8", errors="replace")
    cand_text = Path(cand_diff_path).read_text(encoding="utf-8", errors="replace")

    gt_lines = _added_lines(gt_text)
    cand_lines = _added_lines(cand_text)

    if gt_lines or cand_lines:
        inter = len(gt_lines & cand_lines)
        union = len(gt_lines | cand_lines)
        line_jaccard = inter / union if union else 1.0
        line_recall = inter / len(gt_lines) if gt_lines else 1.0
    else:
        line_jaccard = 1.0
        line_recall = 1.0

    gt_files = _modified_files(gt_text)
    cand_files = _modified_files(cand_text)
    if gt_files:
        file_recall = len(gt_files & cand_files) / len(gt_files)
    else:
        file_recall = 1.0

    composite = (line_jaccard + line_recall + file_recall) / 3.0

    return {
        "line_jaccard": round(line_jaccard, 4),
        "line_recall": round(line_recall, 4),
        "file_recall": round(file_recall, 4),
        "composite": round(composite, 4),
        "gt_added_lines": len(gt_lines),
        "cand_added_lines": len(cand_lines),
        "gt_files": sorted(gt_files),
        "cand_files": sorted(cand_files),
    }

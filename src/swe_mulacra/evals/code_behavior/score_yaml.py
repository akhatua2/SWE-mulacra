"""YAML artifact scoring for GitHub issue template tasks.

Compares a candidate patch's output YAML files against ground-truth YAML files.

Metrics
-------
- field_recall:       fraction of GT field IDs present in candidate
- field_type_acc:     for fields present in both, fraction with matching type
- soph_score:         composite of 3 Soph-specific preferences (0-1 each, mean = 0-1)
  - terminal_present:  is there a "terminal" field? (Soph explicitly added it)
  - agent_is_input:   is "agent" field type "input" (not "dropdown")? (Soph made it free-form)
  - agent_has_example: does "agent" placeholder contain "Claude Code" or "Gemini"?
"""
from __future__ import annotations

import re
import yaml
from pathlib import Path


def _extract_yaml_from_diff(diff_text: str, target_filename: str) -> str | None:
    """Extract the full content of a newly-created file from a unified diff.

    Works for `+++ b/<target_filename>` sections where every content line
    starts with `+` (new file).  Returns the file content with `+` prefix
    stripped, or None if the file is not in the diff.
    """
    # Find the diff hunk for target_filename
    pattern = re.compile(
        r"^\+\+\+ b/" + re.escape(target_filename) + r"\s*$",
        re.MULTILINE,
    )
    m = pattern.search(diff_text)
    if not m:
        return None

    # Walk forward past the hunk header (@@ ... @@)
    remainder = diff_text[m.end():]
    lines = remainder.splitlines()

    content_lines: list[str] = []
    in_hunk = False
    for line in lines:
        if line.startswith("@@"):
            in_hunk = True
            continue
        if in_hunk:
            if line.startswith("diff --git"):
                break  # next file
            if line.startswith("+"):
                content_lines.append(line[1:])  # strip leading +
            # lines starting with " " (context) or "-" are ignored for new files
    return "\n".join(content_lines) if content_lines else None


def _parse_issue_template(yaml_text: str) -> list[dict]:
    """Parse a GitHub issue template YAML body into a list of field dicts.

    Each field dict has: id, type, label, required, placeholder (optional).
    Returns [] on parse failure.
    """
    try:
        data = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        return []
    if not isinstance(data, dict):
        return []
    fields = []
    for item in data.get("body", []):
        if not isinstance(item, dict):
            continue
        ftype = item.get("type", "")
        if ftype == "markdown":
            continue
        fid = item.get("id", "")
        attrs = item.get("attributes", {}) or {}
        fields.append({
            "id": fid,
            "type": ftype,
            "label": attrs.get("label", ""),
            "placeholder": attrs.get("placeholder", ""),
            "options": attrs.get("options", []),
            "required": (item.get("validations", {}) or {}).get("required", False),
        })
    return fields


def _fields_from_diff(diff_text: str, filename: str) -> list[dict]:
    """Extract + parse fields from a single YAML file in a diff."""
    content = _extract_yaml_from_diff(diff_text, filename)
    if content is None:
        return []
    return _parse_issue_template(content)


def compare_yaml_patches(
    gt_diff_path: Path,
    cand_diff_path: Path,
    template_file: str = ".github/ISSUE_TEMPLATE/bug_report.yml",
) -> dict:
    """Compare a candidate patch against ground truth for a GitHub issue template task.

    Returns a dict with:
      field_recall      (0-1): fraction of GT fields present in candidate
      field_type_acc    (0-1): type accuracy for matched fields
      terminal_present  (0/1): binary — is there a "terminal" field?
      agent_is_input    (0/1): binary — is "agent" an input (not dropdown)?
      agent_has_example (0/1): binary — does "agent" placeholder mention Claude Code / Gemini?
      soph_score        (0-1): mean of the 3 Soph-specific metrics
      composite         (0-1): mean(field_recall, field_type_acc, soph_score)
    """
    gt_text = Path(gt_diff_path).read_text(encoding="utf-8")
    cand_text = Path(cand_diff_path).read_text(encoding="utf-8")

    gt_fields = _fields_from_diff(gt_text, template_file)
    cand_fields = _fields_from_diff(cand_text, template_file)

    gt_by_id = {f["id"]: f for f in gt_fields}
    cand_by_id = {f["id"]: f for f in cand_fields}

    # ── field recall ──────────────────────────────────────────────────────────
    if gt_by_id:
        matched_ids = [fid for fid in gt_by_id if fid in cand_by_id]
        field_recall = len(matched_ids) / len(gt_by_id)
    else:
        matched_ids = []
        field_recall = 1.0

    # ── type accuracy (for matched fields) ────────────────────────────────────
    if matched_ids:
        type_matches = sum(
            1 for fid in matched_ids
            if gt_by_id[fid]["type"] == cand_by_id[fid]["type"]
        )
        field_type_acc = type_matches / len(matched_ids)
    else:
        field_type_acc = 0.0

    # ── Soph-specific preference signals ─────────────────────────────────────
    # 1. Does candidate have a "terminal" field? (Soph explicitly added this)
    terminal_present = 1 if "terminal" in cand_by_id else 0

    # 2. Is "agent" field type "input" (free-form), not "dropdown"?
    agent_field = cand_by_id.get("agent", {})
    agent_is_input = 1 if agent_field.get("type") == "input" else 0

    # 3. Does the "agent" placeholder mention Claude Code or Gemini?
    placeholder = str(agent_field.get("placeholder", "")).lower()
    agent_has_example = 1 if ("claude" in placeholder or "gemini" in placeholder) else 0

    soph_score = (terminal_present + agent_is_input + agent_has_example) / 3.0
    composite = (field_recall + field_type_acc + soph_score) / 3.0

    return {
        "field_recall": round(field_recall, 4),
        "field_type_acc": round(field_type_acc, 4),
        "terminal_present": terminal_present,
        "agent_is_input": agent_is_input,
        "agent_has_example": agent_has_example,
        "soph_score": round(soph_score, 4),
        "composite": round(composite, 4),
        "gt_fields": [f["id"] for f in gt_fields],
        "cand_fields": [f["id"] for f in cand_fields],
    }

"""Typed models for eval-dataset records.

These are the canonical shapes for tasks emitted into the eval dataset and
serialized to JSON / JSONL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class Workspace:
    """Repository state needed to reproduce the pre-task workspace."""
    repo_url: str
    branch: str | None
    first_commit_sha: str | None       # earliest commit in the chunk
    last_commit_sha: str | None        # latest commit in the chunk
    base_sha_hint: str | None          # parent of first_commit_sha, used for checkout
    commit_shas: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TaskMetadata:
    """Per-task row in tasks.jsonl. The path fields are dataset-relative."""
    task_id: str
    chunk_id: str
    repo_id: str
    repo_url: str
    branch: str | None
    base_sha_hint: str | None
    first_commit_sha: str | None
    user_id: str | None
    user_persona: str | None
    session_id: str
    commit_subject: str

    # Sizing
    n_user_prompts: int
    trajectory_len: int
    files_changed_count: int
    patch_additions: int
    patch_deletions: int
    patch_len_chars: int
    files_overlap_ratio: float
    quality_score: float

    # Workspace + dep-install context
    detected_languages: list[str]      # e.g. ["python", "javascript"]
    dep_install_hints: list[str]       # e.g. ["pip install -e ."]

    # Artifact paths (relative to dataset root)
    artifact_dir: str
    user_message_path: str
    hint_path: str
    patch_path: str
    workspace_path: str
    trajectory_path: str
    dockerfile_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TaskArtifacts:
    """All files emitted to disk for a single task."""
    user_message: str
    hint: str
    final_patch: str
    workspace: Workspace
    trajectory: list[dict[str, Any]]
    dockerfile: str

    def write_to(self, task_dir: Path) -> None:
        """Persist all artifacts under `task_dir`. Caller ensures the dir exists."""
        import json

        (task_dir / "user_message.txt").write_text(self.user_message + "\n", encoding="utf-8")
        (task_dir / "hint.txt").write_text(self.hint + "\n", encoding="utf-8")
        (task_dir / "final_patch.diff").write_text(self.final_patch + "\n", encoding="utf-8")
        (task_dir / "workspace.json").write_text(
            json.dumps(self.workspace.to_dict(), indent=2), encoding="utf-8"
        )
        (task_dir / "Dockerfile").write_text(self.dockerfile, encoding="utf-8")
        with (task_dir / "trajectory.jsonl").open("w", encoding="utf-8") as f:
            for turn in self.trajectory:
                f.write(json.dumps(turn, ensure_ascii=False) + "\n")

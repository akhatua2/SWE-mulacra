"""Build the SWE-mulacra eval dataset from chunks + synthesized openers.

Layout produced under `output_dir`:

    output_dir/
      README.md
      dataset_card.json          # HF-style summary
      tasks.jsonl                # one TaskMetadata per line
      Dockerfile.base            # multi-language base image source
      install_deps.sh            # helper baked into base image
      build_base.sh              # one-shot: docker build the base image
      tasks/<task_id>/
        Dockerfile               # per-task; FROM swe-mulacra-base:latest
        user_message.txt
        hint.txt
        final_patch.diff
        workspace.json
        trajectory.jsonl
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from swe_mulacra.dataset.docker import (
    BASE_DOCKERFILE,
    INSTALL_DEPS_SCRIPT,
    detect_languages,
    render_task_dockerfile,
)
from swe_mulacra.models import TaskArtifacts, TaskMetadata, Workspace

log = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]")


def _slug(s: str) -> str:
    """Filesystem-safe slug from a chunk_id."""
    return _SAFE_NAME_RE.sub("_", s)


def _as_list(v: Any) -> list:
    if v is None:
        return []
    if hasattr(v, "tolist"):
        return v.tolist()
    return list(v)


# ============================================================================
# CONFIG + RESULT
# ============================================================================
@dataclass(slots=True)
class BuildConfig:
    chunks_parquet: Path
    openers_jsonl: Path
    output_dir: Path
    # Filters
    max_patch_chars: int = 200_000
    max_trajectory_turns: int = 600
    require_workspace_url: bool = True
    require_base_sha: bool = True
    # Whether to skip tasks we've already emitted (idempotent rebuild)
    skip_existing: bool = False


@dataclass(slots=True)
class BuildResult:
    n_emitted: int
    n_skipped: Counter = field(default_factory=Counter)
    output_dir: Path = Path(".")

    def summary(self) -> str:
        lines = [f"emitted {self.n_emitted:,} tasks → {self.output_dir}"]
        if self.n_skipped:
            for reason, count in self.n_skipped.most_common():
                lines.append(f"  skipped [{reason}]: {count:,}")
        return "\n".join(lines)


# ============================================================================
# INPUT LOADING
# ============================================================================
def _load_openers(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            log.warning("skipping malformed line in %s: %s", path, e)
            continue
        if obj.get("status") == "ok" and obj.get("user_message") and obj.get("hint"):
            out[obj["chunk_id"]] = obj
    return out


def _load_chunks(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    # Index by chunk_id for fast lookup
    return df.set_index("chunk_id")


# ============================================================================
# PER-TASK ASSEMBLY
# ============================================================================
def _assemble_artifacts(
    *,
    task_id: str,
    chunk_id: str,
    chunk: pd.Series,
    opener: dict,
) -> tuple[TaskArtifacts, TaskMetadata]:
    files_touched = _as_list(chunk["commit_files"])
    languages = detect_languages(files_touched)

    workspace = Workspace(
        repo_url=str(chunk["workspace_repo_url"]),
        branch=str(chunk["branch"]) if pd.notna(chunk["branch"]) else None,
        first_commit_sha=str(chunk["workspace_first_commit_sha"])
            if pd.notna(chunk["workspace_first_commit_sha"]) else None,
        last_commit_sha=str(chunk["workspace_last_commit_sha"])
            if pd.notna(chunk["workspace_last_commit_sha"]) else None,
        base_sha_hint=str(chunk["workspace_base_sha_hint"])
            if pd.notna(chunk["workspace_base_sha_hint"]) else None,
        commit_shas=_as_list(chunk["commit_shas"]),
    )

    dockerfile = render_task_dockerfile(
        task_id=chunk_id,
        task_id_slug=task_id,
        repo_id=str(chunk["repo_id"]),
        repo_url=workspace.repo_url,
        branch=workspace.branch,
        first_commit_sha=workspace.first_commit_sha,
        base_sha_hint=workspace.base_sha_hint,
        languages=languages,
    )

    commit_messages = _as_list(chunk["commit_messages"])
    commit_subject = commit_messages[0].splitlines()[0] if commit_messages else ""

    artifacts = TaskArtifacts(
        user_message=opener["user_message"],
        hint=opener["hint"],
        final_patch=chunk["final_patch"] or "",
        workspace=workspace,
        trajectory=_as_list(chunk["trajectory"]),
        dockerfile=dockerfile,
    )

    artifact_dir = f"tasks/{task_id}"
    metadata = TaskMetadata(
        task_id=task_id,
        chunk_id=chunk_id,
        repo_id=str(chunk["repo_id"]),
        repo_url=workspace.repo_url,
        branch=workspace.branch,
        base_sha_hint=workspace.base_sha_hint,
        first_commit_sha=workspace.first_commit_sha,
        user_id=str(chunk["user_id"]) if pd.notna(chunk["user_id"]) else None,
        user_persona=str(chunk["user_persona"]) if pd.notna(chunk["user_persona"]) else None,
        session_id=str(chunk["session_id"]),
        commit_subject=commit_subject,
        n_user_prompts=int(chunk["n_user_prompts"]),
        trajectory_len=int(chunk["trajectory_len"]),
        files_changed_count=int(chunk["files_changed_count"]),
        patch_additions=int(chunk["patch_additions"]),
        patch_deletions=int(chunk["patch_deletions"]),
        patch_len_chars=int(chunk["patch_len_chars"]),
        files_overlap_ratio=float(chunk["files_overlap_ratio"]),
        quality_score=float(chunk["quality_score"]),
        detected_languages=languages,
        dep_install_hints=[],   # populated downstream if we add custom hooks
        artifact_dir=artifact_dir,
        user_message_path=f"{artifact_dir}/user_message.txt",
        hint_path=f"{artifact_dir}/hint.txt",
        patch_path=f"{artifact_dir}/final_patch.diff",
        workspace_path=f"{artifact_dir}/workspace.json",
        trajectory_path=f"{artifact_dir}/trajectory.jsonl",
        dockerfile_path=f"{artifact_dir}/Dockerfile",
    )
    return artifacts, metadata


# ============================================================================
# TOP-LEVEL FILES
# ============================================================================
def _emit_base_assets(output_dir: Path) -> None:
    (output_dir / "Dockerfile.base").write_text(BASE_DOCKERFILE, encoding="utf-8")
    (output_dir / "install_deps.sh").write_text(INSTALL_DEPS_SCRIPT, encoding="utf-8")
    (output_dir / "build_base.sh").write_text(
        "#!/usr/bin/env bash\n"
        "# Build the shared multi-language base image used by every per-task Dockerfile.\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        "docker build -f Dockerfile.base -t swe-mulacra-base:latest .\n",
        encoding="utf-8",
    )
    (output_dir / "build_base.sh").chmod(0o755)


def _emit_readme(output_dir: Path, n_tasks: int, languages_seen: Counter) -> None:
    lang_lines = "\n".join(
        f"  - **{lang}**: {count:,} tasks" for lang, count in languages_seen.most_common(8)
    )
    readme = f"""# SWE-mulacra eval dataset

Generated by `swem-build-dataset`. One row per atomic coding-agent eval task.

## Layout

```
.
├── README.md             # this file
├── dataset_card.json     # machine-readable summary
├── tasks.jsonl           # one TaskMetadata row per task
├── Dockerfile.base       # multi-language base image source
├── install_deps.sh       # heuristic dep-installer baked into the base image
├── build_base.sh         # one-shot: docker build -t swe-mulacra-base:latest .
└── tasks/
    └── <task_id>/
        ├── Dockerfile          # per-task; FROM swe-mulacra-base:latest
        ├── user_message.txt    # turn-1 opener for the user simulator
        ├── hint.txt            # SWE-bench-style private spec (simulator only)
        ├── final_patch.diff    # gold patch (eval reference)
        ├── workspace.json      # repo URL, base SHA, branch, commit list
        └── trajectory.jsonl    # original human-agent trajectory (reference)
```

## Quickstart

```bash
# 1. Build the shared base image (only once)
./build_base.sh

# 2. Build the workspace for a single task
cd tasks/<task_id> && docker build -t swe-mulacra-task-<task_id> .

# 3. Run it interactively
docker run --rm -it swe-mulacra-task-<task_id>
# you are now in /workspace, checked out at the pre-task SHA, with deps installed
```

## Loading task metadata

```python
import json
with open("tasks.jsonl") as f:
    tasks = [json.loads(line) for line in f]
print(len(tasks), "tasks")
for t in tasks[:3]:
    print(t["task_id"], "->", t["repo_url"], "@", t["base_sha_hint"])
```

## Eval contract

Each task is a tuple of:

| field             | role                                                          |
|-------------------|---------------------------------------------------------------|
| `user_message`    | given to the user simulator as turn 1                         |
| `hint`            | private context for the simulator (do NOT show to agent)      |
| `workspace`       | repo URL + base SHA; agent operates inside a clone of this    |
| `final_patch`     | gold patch; agent's produced patch is scored against this     |
| `trajectory`      | original human-agent trajectory (reference, not used at eval) |

## Stats

- Total tasks: {n_tasks:,}
- Detected ecosystems:
{lang_lines}
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def _emit_dataset_card(
    output_dir: Path,
    rows: list[dict[str, Any]],
    config: BuildConfig,
) -> None:
    languages_seen: Counter[str] = Counter()
    personas: Counter[str] = Counter()
    repos: set[str] = set()
    total_patch_chars = 0
    total_traj_turns = 0
    for r in rows:
        for lang in r.get("detected_languages") or []:
            languages_seen[lang] += 1
        if r.get("user_persona"):
            personas[r["user_persona"]] += 1
        if r.get("repo_id"):
            repos.add(r["repo_id"])
        total_patch_chars += r.get("patch_len_chars", 0)
        total_traj_turns += r.get("trajectory_len", 0)

    card = {
        "name": "swe-mulacra-eval",
        "version": "0.1.0",
        "description": (
            "Atomic coding-agent eval tasks derived from SWE-chat. Each task "
            "carries a synthesized user opener, a SWE-bench-style hint, a gold "
            "patch, and a per-task Dockerfile that reproduces the workspace."
        ),
        "n_tasks": len(rows),
        "n_repos": len(repos),
        "personas": dict(personas),
        "languages": dict(languages_seen),
        "avg_patch_chars": total_patch_chars // max(len(rows), 1),
        "avg_trajectory_turns": total_traj_turns // max(len(rows), 1),
        "filters": {
            "max_patch_chars": config.max_patch_chars,
            "max_trajectory_turns": config.max_trajectory_turns,
            "require_workspace_url": config.require_workspace_url,
            "require_base_sha": config.require_base_sha,
        },
        "schema_version": 1,
    }
    (output_dir / "dataset_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")


# ============================================================================
# MAIN ENTRY
# ============================================================================
def build_eval_dataset(config: BuildConfig) -> BuildResult:
    """Materialize the eval dataset on disk according to `config`."""
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "tasks").mkdir(exist_ok=True)

    log.info("loading chunks from %s", config.chunks_parquet)
    chunks = _load_chunks(config.chunks_parquet)
    log.info("loaded %d chunks", len(chunks))

    log.info("loading openers from %s", config.openers_jsonl)
    openers = _load_openers(config.openers_jsonl)
    log.info("loaded %d openers (status=ok)", len(openers))

    rows: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()

    for cid, opener in openers.items():
        if cid not in chunks.index:
            skipped["opener_without_chunk"] += 1
            continue
        chunk = chunks.loc[cid]

        # --- validation gates -------------------------------------------
        if config.require_workspace_url:
            url = chunk.get("workspace_repo_url")
            if url is None or pd.isna(url) or not str(url).strip():
                skipped["no_workspace_url"] += 1
                continue
        if config.require_base_sha:
            sha = chunk.get("workspace_base_sha_hint")
            if sha is None or pd.isna(sha) or not str(sha).strip():
                skipped["no_base_sha"] += 1
                continue
        if str(chunk["repo_id"]) == "nan" or pd.isna(chunk["repo_id"]):
            skipped["nan_repo_id"] += 1
            continue
        if int(chunk["patch_len_chars"]) > config.max_patch_chars:
            skipped["oversized_patch"] += 1
            continue
        if int(chunk["trajectory_len"]) > config.max_trajectory_turns:
            skipped["long_trajectory"] += 1
            continue

        task_id = _slug(cid)
        task_dir = output_dir / "tasks" / task_id

        if config.skip_existing and task_dir.exists() and (task_dir / "Dockerfile").exists():
            skipped["already_emitted"] += 1
            continue

        try:
            artifacts, metadata = _assemble_artifacts(
                task_id=task_id, chunk_id=cid, chunk=chunk, opener=opener
            )
        except ValueError as e:
            log.warning("could not assemble task %s: %s", cid, e)
            skipped["assemble_error"] += 1
            continue

        task_dir.mkdir(parents=True, exist_ok=True)
        artifacts.write_to(task_dir)
        rows.append(metadata.to_dict())

    # --- tasks.jsonl ----------------------------------------------------
    with (output_dir / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # --- shared assets --------------------------------------------------
    _emit_base_assets(output_dir)

    # --- summary docs ---------------------------------------------------
    languages_seen: Counter[str] = Counter()
    for r in rows:
        for lang in r.get("detected_languages") or []:
            languages_seen[lang] += 1
    _emit_readme(output_dir, len(rows), languages_seen)
    _emit_dataset_card(output_dir, rows, config)

    return BuildResult(n_emitted=len(rows), n_skipped=skipped, output_dir=output_dir)

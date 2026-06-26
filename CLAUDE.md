# SWE-mulacra

Calibrated user simulators for realistic evaluation of coding agents on SWE-chat trajectories.

## What this builds

Takes raw SWE-chat data (real Claude Code sessions from users) and produces a structured eval dataset. Each task = one real coding session, packaged as:
- `user_message.txt` — the original coding request (reformulated as a clear task)
- `hint.txt` — task hint / spec
- `final_patch.diff` — the ground-truth code changes
- `workspace.json` — repo + commit SHA needed to reproduce the start state
- `trajectory.jsonl` — the full agent conversation
- `Dockerfile` — environment to run evaluation in

## Layout

```
src/swe_mulacra/       # real package code (the only place permanent code lives)
  models.py            # TaskMetadata, TaskArtifacts, Workspace dataclasses
  dataset/             # dataset builder + CLI
    builder.py         # main build logic
    cli.py             # swem-build-dataset entrypoint
  docker/              # Dockerfile generation
    render.py

data/swe-chat/         # gitignored — raw SWE-chat download + built eval dataset
  eval_dataset/tasks/  # built output, one dir per task

paper/                 # LaTeX source (build artifacts gitignored)

scripts/               # SCRATCH SPACE — never commit; clean before every push
```

## Rules

- `scripts/` is a scratch space for exploration. **Always delete contents before pushing.** Real code goes in `src/`.
- `data/swe-chat/` is gitignored — it's large raw data, not committed.
- Use `uv` for all Python env management.

## Setup

```bash
uv sync
uv run swem-build-dataset --help
```

## Data pipeline

1. Download SWE-chat → `data/swe-chat/`
2. Run chunking (via `swem-build-dataset`) → `data/swe-chat/eval_dataset/`
3. Push eval dataset to HuggingFace for safe storage

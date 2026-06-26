# SWE-mulacra

Calibrated user simulators for realistic evaluation of coding agents on SWE-chat trajectories.

## Research goal

Build a **user simulator** that can replicate how a real developer steers a coding agent.
Two independent lines of work:

1. **Simulator** (`src/swe_mulacra/simulator/`) — generate a text persona for a user from their
   SWE-chat history, then use it to simulate their next message during an agent session.
   This module is self-contained; swap in better persona-generation methods over time.

2. **Evals** (`src/swe_mulacra/evals/`) — measure whether the simulator produces behavior
   close to what the real user would have done. Each eval approach lives in its own subpackage.
   `evals/code_behavior/` is the first: run mini-swe-agent with and without the simulator,
   render the final artifact (screenshot for frontend tasks), compare to ground truth.

## Layout

```
src/swe_mulacra/
  models.py              # TaskMetadata, TaskArtifacts, Workspace dataclasses
  dataset/               # builds eval tasks from raw SWE-chat data
    builder.py           # main build logic
    cli.py               # swem-build-dataset
    docker.py            # Dockerfile generation for tasks
  simulator/             # user simulator — independently extensible
    base.py              # UserSim (persona-backed) + NoOpUserSim (baseline)
    persona.py           # approach 1: distill text persona from SWE-chat history
  evals/                 # eval harnesses — independently extensible
    code_behavior/       # compare agent output with/without user sim
      runner.py          # run without_user / with_user conditions via mini-swe-agent
      render.py          # helper: apply patch → start app → Playwright screenshot
      score.py           # SSIM + pixel-diff for screenshot tasks
      score_yaml.py      # field-level scoring for YAML artifact tasks
      cli.py             # swem-run-eval  /  swem-build-persona  /  swem-analyze

data/                    # all gitignored — large raw/generated data
  swe-chat/
    eval_dataset/
      tasks/<task_id>/   # one dir per task — MUST contain:
        Dockerfile          # workspace environment
        user_message.txt    # initial (vague) task request
        final_patch.diff    # ground truth patch
        workspace.json      # repo_url, base_sha
        eval.py             # task-specific scorer: --candidate / --ground-truth → JSON
        trajectory.jsonl    # original session trajectory
        # screenshot tasks also include:
        render_config.json  # app startup commands + ports
        screenshot.js       # Playwright script
        seed.sql            # DB seed fixture
    conversations/         # train.parquet — source for persona distillation
  personas/                # distilled user personas (USER.md, PERSONA.md, …)
  runs/<exp>/<task_id>/    # experiment outputs — all results live here, not separate
    ground_truth/
      submission.diff
    run_1/
      without_user/
        submission.diff
        <task_id>.traj.json
      with_user/
        submission.diff
        <task_id>.traj.json
    run_2/ ...
    run_3/ ...
    results.json           # aggregated scores across all runs

paper/                   # LaTeX source (build artifacts gitignored)
scripts/                 # SCRATCH SPACE — delete contents before every push
```

## Rules

- `scripts/` is a scratch space. **Delete contents before pushing.** Real code goes in `src/`.
- `data/` is entirely gitignored. Never commit anything under it.
- Use `uv` for all Python env management. No pip.
- No imports between `simulator/` and `evals/` sub-packages — they depend only on shared `models.py`.
- External deps for simulator + evals: `anthropic` and `minisweagent` only.
- Every task directory **must** have an `eval.py`. The harness errors out if it is missing.
  `eval.py` is the only place where task-specific scoring logic lives — the harness src is agnostic.
- All experiment outputs live under `data/runs/` — no separate `results/` directories.
  For PR reporting, read `results.json` directly from the run directory.

## Setup

```bash
uv sync
uv run swem-build-dataset --help
uv run swem-run-eval --help
uv run swem-build-persona --help
```

## Data pipeline

1. Download SWE-chat → `data/swe-chat/`
2. `swem-build-dataset` → `data/swe-chat/eval_dataset/`
3. `swem-build-persona --user-id <id>` → `data/personas/<id>/`
4. `swem-run-eval --task-id <id> --output data/runs/exp1`
5. Push eval dataset / results to HuggingFace for safe storage

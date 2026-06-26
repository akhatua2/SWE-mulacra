# SWE-mulacra

Calibrated user simulators for realistic evaluation of coding agents on SWE-chat trajectories.

## What is this?

Real developer sessions (SWE-chat) show that users don't just approve — they steer agents by
adding work, catching mistakes, and redirecting. This project builds a **user simulator** that
replicates that steering behavior for a specific real user, then measures how well it works.

Two independent components:

| Component | Location | Purpose |
|---|---|---|
| **Simulator** | `src/swe_mulacra/simulator/` | Generate user behavior from SWE-chat history |
| **Evals** | `src/swe_mulacra/evals/` | Measure simulator quality via different methodologies |

## Simulator

Current approach (`simulator/persona.py`): distill a text persona from the user's past SWE-chat
messages, then use it to generate the next message during an agent session.

```python
from swe_mulacra.simulator.persona import build_persona, load_persona
from swe_mulacra.simulator.base import UserSim, NoOpUserSim

persona = build_persona("cteyton", parquet_path="data/swe-chat/conversations/train.parquet")
sim = UserSim(persona)
msg = sim.opening("Refactor the RemediationHistoryCard to group actions by file")
```

## Evals

### code_behavior (current)

Run mini-swe-agent on a task in three conditions, render the final artifact, compare visually:

| Condition | Description |
|---|---|
| A | Ground truth — the real user's actual patch |
| B | Agent alone — no user interaction |
| C | Agent + user sim — simulator steers the agent |

```bash
uv run swem-build-persona --user-id cteyton
uv run swem-run-eval --task-id U1_04f9c6b0-e650-4aec-91c6-74cd2376fecc --output data/runs/exp1
```

## Setup

```bash
uv sync
```

Requires:
- `ANTHROPIC_API_KEY` in environment
- `bun` (for rendering frontend tasks)
- Chrome at `/Applications/Google Chrome.app/...` (for Playwright screenshots)
- `@playwright/mcp` installed globally: `npm i -g @playwright/mcp`

## Data (gitignored)

```
data/swe-chat/        # raw SWE-chat + built eval tasks
data/personas/        # distilled user personas
data/renders/         # ground-truth screenshots
data/runs/            # experiment outputs
```

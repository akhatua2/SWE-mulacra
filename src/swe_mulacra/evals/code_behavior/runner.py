"""Run experiment conditions B and C using mini-swe-agent.

Condition B: agent alone — gets the task description, no user interruptions.
Condition C: agent + user sim — user sim roleplays a specific developer persona.

Both conditions run inside the task's pre-built Docker image (/workspace).
The agent's final git diff is returned as the submission patch.
"""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments import get_environment
from minisweagent.models import get_model

from swe_mulacra.simulator.base import UserSim, NoOpUserSim

logger = logging.getLogger("swe_mulacra.eval.runner")

# ── Agent prompt templates ────────────────────────────────────────────────────

_SYSTEM = """\
You are a software engineer working inside a Docker container at /workspace.
A human user will give you a task. They may send follow-up messages tagged [user]
mid-session — read them and adapt. Always include at least one bash command per response."""

_INSTANCE = """\
<user_request>
{{task}}
</user_request>

Work iteratively: explore the code, make changes, verify they work.
Modify source files under /workspace. Do not modify tests or config files.

When done, submit your changes:
  Step 1: git diff > patch.txt
  Step 2: Inspect patch.txt.
  Step 3: echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt

You CANNOT continue after submitting."""

_OBSERVATION = """\
{% if output.exception_info %}<exception>{{output.exception_info}}</exception>{% endif %}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 8000 %}<output>{{ output.output }}</output>
{% else %}<output_head>{{ output.output[:4000] }}</output_head>
<elided>{{ output.output | length - 8000 }} chars elided</elided>
<output_tail>{{ output.output[-4000:] }}</output_tail>{% endif %}"""


# ── UserSim-aware agent subclass ──────────────────────────────────────────────

class _AgentWithUser(DefaultAgent):
    """DefaultAgent subclass that consults a UserSim after each step."""

    def __init__(self, model, env, *, user_sim, original_task, **kwargs):
        super().__init__(model, env, **kwargs)
        self.user_sim = user_sim
        self.original_task = original_task

    def run(self, task: str = "", **kwargs) -> dict:
        # Replace the raw task with the user sim's opening paraphrase.
        opening = self.user_sim.opening(task)
        return super().run(task=opening, **kwargs)

    def step(self) -> list[dict]:
        out = super().step()
        if self.messages and self.messages[-1].get("role") == "exit":
            return out
        # Extract the last assistant text + observation for the sim to evaluate.
        last_asst = next((m for m in reversed(self.messages) if m.get("role") == "assistant"), {})
        last_obs = next((m for m in reversed(self.messages) if m.get("role") in ("tool", "user")), {})
        decision = self.user_sim.decide(
            step=self.n_calls,
            assistant_text=str(last_asst.get("content") or ""),
            observation=str(last_obs.get("content") or ""),
            original_task=self.original_task,
        )
        if decision["decision"] == "interject" and decision["message"].strip():
            self.add_messages(
                self.model.format_message(role="user", content=f"[user] {decision['message']}")
            )
        return out


# ── Public API ────────────────────────────────────────────────────────────────

def run_condition(
    task_id: str,
    task_dir: Path,
    condition: str,
    output_dir: Path,
    *,
    agent_model: str = "anthropic/claude-sonnet-4-6",
    user_sim: UserSim | NoOpUserSim,
    skip_docker_build: bool = False,
) -> str | None:
    """Run one condition (B or C) for a single task.

    Builds the task's Docker image, runs the agent, and returns the patch
    string (git diff). Returns None if the run fails.

    Args:
        task_id: Used for the Docker image tag and output directory name.
        task_dir: Path to the task directory (contains user_message.txt, Dockerfile).
        condition: "B" or "C" — used for output naming only.
        output_dir: Root directory; trajectories saved under output_dir/condition_<X>/.
        agent_model: LiteLLM-format model name for the coding agent.
        user_sim: Pre-built UserSim (C) or NoOpUserSim (B).
        skip_docker_build: If True, assume the image already exists.
    """
    task_dir = Path(task_dir)
    cond_dir = Path(output_dir) / condition
    cond_dir.mkdir(parents=True, exist_ok=True)

    image_tag = f"swe-mulacra-{task_id}".lower()

    if not skip_docker_build:
        logger.info("Building Docker image %s ...", image_tag)
        subprocess.run(
            ["docker", "build", "-t", image_tag, "."],
            cwd=task_dir, check=True,
        )

    user_message = (task_dir / "user_message.txt").read_text(encoding="utf-8").strip()

    model = get_model(agent_model, config={
        "observation_template": _OBSERVATION,
        "format_error_template": "Tool call error:\n<error>{{error}}</error>\nUse bash.",
        "model_kwargs": {"drop_params": True, "temperature": 0.0},
    })
    env = get_environment({
        "environment_class": "docker",
        "image": image_tag,
        "cwd": "/workspace",
        "timeout": 60,
        "env": {"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R"},
    })

    agent = _AgentWithUser(
        model, env,
        user_sim=user_sim,
        original_task=user_message,
        system_template=_SYSTEM,
        instance_template=_INSTANCE,
        output_path=cond_dir / f"{task_id}.traj.json",
    )

    logger.info("Running condition %s for task %s ...", condition, task_id)
    try:
        info = agent.run(user_message)
        submission = info.get("submission") or ""
        logger.info(
            "Condition %s done: exit=%s steps=%d cost=$%.4f usersim_interjections=%d",
            condition, info.get("exit_status"), agent.n_calls, agent.cost,
            user_sim.n_interjections,
        )
        if submission:
            (cond_dir / "submission.diff").write_text(submission, encoding="utf-8")
        return submission
    except Exception:
        logger.error("Condition %s failed for task %s", condition, task_id, exc_info=True)
        return None

"""LLM-backed user simulator for condition C of the experiment.

UserSim  — roleplays a specific developer using their distilled persona.
NoOpUserSim — condition B: passes the raw task through, never interjects.

Both expose the same two-method interface:
    opening(task: str) -> str           first message the user sends
    decide(step, assistant_text, observation, original_task) -> dict
"""
from __future__ import annotations

import json
import logging

import anthropic
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("swe_mulacra.eval.user_sim")


class UserSim:
    def __init__(
        self,
        persona: dict[str, str],
        *,
        model: str = "claude-haiku-4-5-20251001",
        intervene_every: int = 1,
        max_interjections: int = 8,
    ) -> None:
        self._client = anthropic.Anthropic()
        self.model = model
        self.intervene_every = intervene_every
        self.max_interjections = max_interjections
        self.n_interjections = 0
        self.cost = 0.0

        persona_block = "\n\n".join(
            f"## {k}\n{v.strip()}" for k, v in persona.items() if v.strip()
        )
        self._system = (
            "You are simulating a specific software engineer using an AI coding assistant.\n\n"
            f"{persona_block}\n\n---\n\n"
            "Watch the assistant work and decide whether to stay silent or interject.\n"
            "Follow the persona's communication style exactly.\n"
            "Do NOT dictate exact file paths, function names, or the fix.\n"
            "Prefer silence — only interject when this user genuinely would.\n\n"
            "Reply with JSON only: {\"decision\": \"continue\"|\"interject\", \"message\": \"<text>\"}"
        ) if persona_block else (
            "You are simulating a developer watching an AI coding assistant.\n"
            "Prefer staying silent. Interject only if something looks clearly wrong.\n"
            "Reply with JSON only: {\"decision\": \"continue\"|\"interject\", \"message\": \"<text>\"}"
        )

    def opening(self, task: str) -> str:
        """Rewrite the task opening in the user's own voice.

        Preserves ALL technical details — only adapts tone/style.
        Uses XML delimiters to avoid JSON encoding issues with multiline plans.
        """
        prompt = (
            "Rewrite the following task request in your own voice and communication style.\n\n"
            "RULES:\n"
            "- Preserve EVERY technical detail, file path, class name, CSS class, "
            "code snippet, and implementation requirement. Do NOT shorten or omit anything.\n"
            "- Adapt only tone and phrasing to match your style.\n"
            "- If the original is a detailed implementation plan, keep it as a detailed plan.\n\n"
            "Wrap your rewrite in <message> tags:\n"
            "<message>\nyour rewrite here\n</message>\n\n"
            f"Task:\n---\n{task}\n---"
        )
        try:
            resp = self._client.messages.create(
                model=self.model, max_tokens=2000,
                system=self._system,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text
            self.cost += (resp.usage.input_tokens + resp.usage.output_tokens) * 1e-6
            import re
            m = re.search(r"<message>(.*?)</message>", text, re.DOTALL)
            if m:
                return m.group(1).strip()
        except Exception as exc:
            logger.warning("UserSim opening failed: %s", exc)
        return task

    def decide(self, *, step: int, assistant_text: str, observation: str, original_task: str) -> dict:
        """Return {"decision": "continue"|"interject", "message": "..."}."""
        _silent = {"decision": "continue", "message": ""}
        if step % self.intervene_every != 0 or self.n_interjections >= self.max_interjections:
            return _silent
        result = self._call(
            f"Step {step}.\n\nASSISTANT:\n---\n{assistant_text[:2000]}\n---\n\n"
            f"OBSERVATION:\n---\n{observation[:2000]}\n---\n\n"
            f"Original task:\n---\n{original_task[:2000]}\n---\n\nDecide. JSON only."
        )
        if result.get("decision") == "interject":
            self.n_interjections += 1
        return result

    def _call(self, user_prompt: str) -> dict:
        try:
            resp = self._client.messages.create(
                model=self.model, max_tokens=400,
                system=self._system,
                messages=[{"role": "user", "content": user_prompt}],
            )
            text = resp.content[0].text.strip()
            self.cost += (resp.usage.input_tokens + resp.usage.output_tokens) * 1e-6
            if "```" in text:
                text = text.split("```")[1].lstrip("json").strip()
            return json.loads(text)
        except Exception as exc:
            logger.warning("UserSim call failed: %s", exc)
            return {"decision": "continue", "message": ""}


class ViaSimUserSim(UserSim):
    """The sim owns the task — introduces it naturally, reveals context progressively.

    Unlike UserSim (which preserves all task details in the opener), this class
    acts as the actual user: it decides what to say first, how vague to be, and
    when to share more context as the session unfolds.

    The agent never sees user_message.txt directly.
    """

    def opening(self, task: str) -> str:
        """Generate the first message a real user with this persona would send."""
        prompt = (
            "You have a task you want your AI coding assistant to help with.\n\n"
            "Write your FIRST message to the assistant exactly as you naturally would — "
            "in your own voice, at your typical level of vagueness.\n\n"
            "Guidelines:\n"
            "- Don't dump everything at once. Real developers often start with a short "
            "description of the symptom or goal, not a full spec.\n"
            "- Match your persona's communication style (terse/verbose, formal/casual).\n"
            "- You may withhold details you'd normally reveal only when the agent asks "
            "or goes in the wrong direction.\n"
            "- Do NOT say 'I have a task for you' or any meta-preamble.\n\n"
            "Wrap your message in <message> tags:\n"
            "<message>\nyour first message here\n</message>\n\n"
            f"Full task context (yours to reveal as you see fit):\n---\n{task}\n---"
        )
        try:
            resp = self._client.messages.create(
                model=self.model, max_tokens=600,
                system=self._system,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.content[0].text
            self.cost += (resp.usage.input_tokens + resp.usage.output_tokens) * 1e-6
            import re
            m = re.search(r"<message>(.*?)</message>", text, re.DOTALL)
            if m:
                return m.group(1).strip()
        except Exception as exc:
            logger.warning("ViaSimUserSim opening failed: %s", exc)
        return task

    def decide(self, *, step: int, assistant_text: str, observation: str, original_task: str) -> dict:
        """Decide whether to steer, correct, or reveal more context from the original task."""
        _silent = {"decision": "continue", "message": ""}
        if step % self.intervene_every != 0 or self.n_interjections >= self.max_interjections:
            return _silent
        result = self._call(
            f"Step {step}.\n\nASSISTANT:\n---\n{assistant_text[:2000]}\n---\n\n"
            f"OBSERVATION:\n---\n{observation[:2000]}\n---\n\n"
            f"Full task context (you can reveal any part of this the agent needs):\n"
            f"---\n{original_task[:2000]}\n---\n\n"
            "Decide: stay silent, correct a mistake, or share more context from the task "
            "that the agent needs right now. JSON only."
        )
        if result.get("decision") == "interject":
            self.n_interjections += 1
        return result


class NoOpUserSim:
    """Condition A: agent gets the raw task verbatim, no interjections ever."""
    n_interjections = 0
    cost = 0.0

    def opening(self, task: str) -> str:
        return task

    def decide(self, **_) -> dict:
        return {"decision": "continue", "message": ""}

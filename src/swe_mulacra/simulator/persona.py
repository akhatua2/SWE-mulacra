"""Build and load user persona files from SWE-chat data.

Usage:
    persona = build_persona("cteyton", parquet_path, output_dir=Path("data/personas"))
    persona = load_persona("cteyton", Path("data/personas"))

Output structure (data/personas/<user_id>/):
    USER.md         entry point: who they are + how to roleplay them
    PERSONA.md      background, expertise, working style
    STYLE.md        how they literally type
    PREFERENCES.md  what they correct, reject, or accept silently
"""
from __future__ import annotations

import re
import random
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_FILES = ("USER.md", "PERSONA.md", "STYLE.md", "PREFERENCES.md")


def build_persona(
    user_id: str,
    parquet_path: Path,
    output_dir: Path | None = None,
    *,
    max_samples: int = 40,
    model: str = "claude-sonnet-4-6",
) -> dict[str, str]:
    """Distill a user's message history into four persona files.

    Reads all user-role messages for user_id from the SWE-chat conversations
    parquet, samples up to max_samples of them, and asks Claude to synthesize
    the persona. Saves files under output_dir/<user_id>/ if provided.
    Returns dict with keys USER.md, PERSONA.md, STYLE.md, PREFERENCES.md.
    """
    df = pd.read_parquet(parquet_path)
    prompts = (
        df.loc[(df["user_id"] == user_id) & (df["role"] == "user"), "content"]
        .dropna()
        .astype(str)
        .str.strip()
        .tolist()
    )
    prompts = [p for p in prompts if p]
    if not prompts:
        raise ValueError(f"No user-role messages found for user_id={user_id!r}")

    sample = random.sample(prompts, min(len(prompts), max_samples))
    sample_text = "\n\n---\n\n".join(f"[{i+1}] {p}" for i, p in enumerate(sample))

    resp = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=4096,
        messages=[{"role": "user", "content": _prompt(user_id, sample_text, len(prompts))}],
    )
    raw = resp.content[0].text

    files = {tag: _extract(raw, tag) for tag in _FILES}

    if output_dir:
        save_dir = Path(output_dir) / user_id
        save_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in files.items():
            (save_dir / fname).write_text(content + "\n", encoding="utf-8")

    return files


def load_persona(user_id: str, personas_dir: Path) -> dict[str, str]:
    """Load previously-built persona files from personas_dir/<user_id>/."""
    user_dir = Path(personas_dir) / user_id
    if not user_dir.exists():
        raise FileNotFoundError(f"No persona for {user_id!r} at {user_dir}")
    return {f: (user_dir / f).read_text(encoding="utf-8") for f in _FILES if (user_dir / f).exists()}


def _extract(text: str, tag: str) -> str:
    m = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def _prompt(user_id: str, sample_text: str, total: int) -> str:
    return f"""You are analyzing the message history of a software engineer named '{user_id}' \
to build persona files for a user simulator.

Below are {len(sample_text.split('---'))} sampled messages (out of {total} total):

{sample_text}

Write four persona files as XML-tagged sections.

<USER.md>
# Role
1-2 sentences: how to roleplay as this user.

# Quick Start
3 bullet points: most important behavioral rules to convince an observer this is really {user_id}.
</USER.md>

<PERSONA.md>
# Background
Technical background, expertise level, stack, kinds of projects.

# Working Style
How they approach problems: plan first? Systematic or exploratory?
</PERSONA.md>

<STYLE.md>
# How They Type
Message structure, length, recurring patterns, characteristic phrases.

# Vocabulary
Technical terms they use; distinctive words or commands.
</STYLE.md>

<PREFERENCES.md>
# What They Correct
Triggers for a course-correction or pushback.

# What They Accept
What earns a silent "commit" without correction.

# Implicit Standards
Unstated rules they seem to enforce.
</PREFERENCES.md>

Ground everything in evidence from the actual messages. Do not invent details."""

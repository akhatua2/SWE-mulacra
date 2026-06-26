"""Shared library for chunkers: cleaning, filtering, scoring."""
import re

NOISE_PATTERNS = [
    re.compile(r"<task-notification>"),
    re.compile(r"\[OMX_TMUX_INJECT\]"),
    re.compile(r"\[OMX\]"),
    re.compile(r"^\s*Base directory for this skill:", re.MULTILINE),
    re.compile(r"^\s*Tool loaded\.\s*$", re.MULTILINE),
    re.compile(r"^\s*\[Request interrupted by user"),
    re.compile(r"^\s*<system_instruction>"),
    re.compile(r"^\s*This session is being continued from a previous conversation"),
    re.compile(r"^\s*<local-command-caveat>"),
    re.compile(r"^\s*<local-command-stdout>"),
    re.compile(r"^\s*<bash-input>"),
    re.compile(r"^\s*<command-message>"),
    re.compile(r"^\s*<command-name>"),
    # Framework skill-loader / agent-activation boilerplate
    re.compile(r"IT IS CRITICAL THAT YOU FOLLOW THIS COMMAND", re.IGNORECASE),
    re.compile(r"LOAD the FULL.*workflow", re.IGNORECASE | re.DOTALL),
    re.compile(r"LOAD the FULL.*agent file", re.IGNORECASE | re.DOTALL),
    re.compile(r"NEVER break character until given an exit command", re.IGNORECASE),
    re.compile(r"You must fully embody this agent's persona", re.IGNORECASE),
    re.compile(r"<agent-activation\s+CRITICAL", re.IGNORECASE),
    re.compile(r"<command_purpose>"),
    re.compile(r"Invoke the (\w+:)?(?:writing|systematic|using)[-\w]*\s+skill"),
    re.compile(r"^\s*#\s+\w+\s+Command\s*$", re.MULTILINE),  # "# Review Command" headers
]

# A prompt is "slash-command-only" if it's just a /command invocation
SLASH_ONLY = re.compile(
    r"^\s*(?:<command[^>]*>[^<]*</command[^>]*>\s*)+\s*$", re.MULTILINE
)

# Continuation/follow-up starts that indicate not-a-new-task
FOLLOWUP_STARTS = re.compile(
    r"^(continue|yes|no|ok|okay|thanks|great|awesome|cool|perfect|"
    r"how'?s|what'?s|hmm|huh|wait|hold on|stop|fix|try|use|"
    r"i meant|actually|also|and|but|then|next|go ahead|"
    r"add|remove|change|update|show|run|run it|please)\b",
    re.IGNORECASE,
)

# Imperative task verbs that signal a real coding task
TASK_VERBS = re.compile(
    r"\b(implement|create|build|add|write|design|refactor|fix|"
    r"update|change|modify|migrate|rename|move|delete|remove|"
    r"replace|extract|inline|introduce|setup|set up|configure|"
    r"port|convert|integrate|merge|split|simplify|optimize|"
    r"debug|investigate|reproduce|review|cleanup|clean up|"
    r"document|test|extend|enable|disable|"
    r"please (add|fix|create|implement|update|change|make|write|build))\b",
    re.IGNORECASE,
)

# Code/file references that suggest a task is about modifying code
CODE_REFS = re.compile(
    r"(@[\w/.-]+|`[\w./-]+`|/[\w/.-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|"
    r"c|cpp|h|md|html|css|scss|json|yaml|yml|toml|swift|kt|rb|php))",
)

# Question-style starts that suggest status check, not new task
STATUS_CHECK = re.compile(
    r"^(how'?s|what'?s|where'?s|why|when|who|is (it|the|that)|"
    r"are (the|we|you)|does |did |will |would |could |can you (check|see|show))\b",
    re.IGNORECASE,
)


def is_task_start(text: str) -> bool:
    """Stronger 'task start' check than is_substantial.

    A task-start has:
    - Length >= 12 words OR contains code references
    - Contains a task verb OR explicit code references
    - Doesn't look like a status check / progress query
    """
    if not text:
        return False
    words = text.split()
    if len(words) < 5:
        return False
    head = text[:120].strip()
    # Reject status-check questions outright
    if STATUS_CHECK.match(head):
        return False
    # Has a task verb?
    has_verb = bool(TASK_VERBS.search(text[:600]))
    # Has code reference?
    has_code = bool(CODE_REFS.search(text[:1000]))
    # Long enough to be a real ask?
    long_enough = len(words) >= 12
    return has_verb or has_code or long_enough


def is_noise_prompt(text: str) -> bool:
    """True if the prompt is a system/skill/wrapper injection (not real user typing)."""
    if not isinstance(text, str) or not text.strip():
        return True
    head = text[:400]
    if any(p.search(head) for p in NOISE_PATTERNS):
        return True
    if SLASH_ONLY.match(text.strip()):
        return True
    # Skill / command template structure: starts with markdown heading and
    # contains skill-template markers
    s = text.strip()
    if s.startswith("# ") or s.startswith("## "):
        first_chunk = s[:2000]
        template_markers = [
            "## Overview", "## Instructions", "## Process", "## Steps",
            "## When Invoked", "## Introduction", "## Implementation",
            "## Usage", "## Arguments", "## Examples", "## When to use",
            "**Wave**:", "**Agent**:", "**Command**:", "**Arguments**:",
            "**PR**:", "**Role**:", "**Task**:", "**Goal**:",
            "<command_purpose>", "<role>Senior", "<process>",
            "Execute the following steps", "Parse the input below",
            "You are a coding agent executing a task autonomously",
            "## 手順", "## 概要", "## 使用方法",  # Japanese: steps/overview/usage
            "## 步骤", "## 概述",                     # Chinese: steps/overview
        ]
        hits = sum(1 for m in template_markers if m in first_chunk)
        # Count ## subheaders in the first 2000 chars (templates have many)
        subheader_count = first_chunk.count("\n## ") + first_chunk.count("\n### ")
        # Count **Bold**: labels (template formatting)
        bold_label_count = len(re.findall(r"\*\*[^*\n]{2,30}\*\*[:：]", first_chunk))
        if hits >= 1 and len(s) > 200:
            return True
        # Structural fallback: long + many headers + bold labels = likely template
        if len(s) > 400 and (subheader_count >= 2 or bold_label_count >= 3):
            return True
    return False


def strip_tool_echo(text: str) -> str:
    """Remove the tool-output portion that follows the user's typed text."""
    if not isinstance(text, str):
        return ""
    for marker in ["\nCalled the ", "\n<path>", "\n<tool_use", "\n<tool_result"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    # Also strip a trailing <command-args> remainder from slash-command stubs
    return text.strip()


def clean_prompt(text: str) -> str | None:
    """Return cleaned typed text, or None if it's pure noise."""
    if is_noise_prompt(text):
        return None
    return strip_tool_echo(text)


def is_substantial(text: str) -> bool:
    """True if this prompt represents a 'new task' rather than a short followup."""
    if not text:
        return False
    words = text.split()
    if len(words) < 8:
        return False
    head = text[:80].strip()
    if FOLLOWUP_STARTS.match(head):
        # could still be substantial if long
        return len(words) >= 30
    return True


def extract_prompts_from_context_md(md: str) -> list[str]:
    """Parse session_logs.context_md into individual prompt strings, cleaned."""
    if not isinstance(md, str) or not md.strip():
        return []
    parts = re.split(r"^###\s+Prompt\s+\d+\s*$", md, flags=re.MULTILINE)
    out = []
    for p in parts[1:]:
        cleaned = p.strip()
        if "--- CONVERSATION ---" in cleaned:
            m = re.search(r"### User#\d+:\s*(.+?)(?=### Assistant#|\Z)", cleaned, re.DOTALL)
            if m:
                cleaned = m.group(1).strip()
            else:
                cleaned = ""
        c = clean_prompt(cleaned)
        if c:
            out.append(c)
    return out


def score_chunk(prompts: list[str], patch_len: int, trajectory_len: int,
                files_changed: int, n_user_prompts_raw: int,
                edit_tool_count: int = -1, files_overlap_ratio: float = -1.0) -> dict:
    """Compute a chunk quality score and label.

    Higher score = more atomic, simulator-friendly.
    Returns: {score: 0-1, label: str, reasons: list, n_task_starts: int}
    """
    score = 1.0
    reasons = []

    if not prompts:
        return {"score": 0.0, "label": "empty_prompts", "reasons": ["no clean prompts"],
                "n_task_starts": 0}

    # 1. First prompt must look like a task start (this is what the simulator gets)
    first_is_task = is_task_start(prompts[0])
    if not first_is_task:
        reasons.append("first_prompt_not_task_like")
        score -= 0.4

    # 1b. Penalty if first prompt looks like a skill-template/doc heading
    fp = prompts[0].strip()
    if (fp.startswith("# ") or fp.startswith("## ")) and len(fp) > 200:
        reasons.append("first_prompt_markdown_template")
        score -= 0.35

    # 2. Count "task-start" prompts (not just substantial)
    n_starts = sum(1 for p in prompts if is_task_start(p))
    if n_starts == 0:
        reasons.append("no_task_start_prompt")
        score -= 0.3
    elif n_starts == 1:
        reasons.append("ideal_single_task")
        score += 0.3
    elif n_starts >= 3:
        reasons.append(f"multi_task_starts_{n_starts}")
        score -= 0.2 * min(1.0, (n_starts - 1) / 3)

    # 3. Patch sanity
    if patch_len == 0:
        return {"score": 0.0, "label": "empty_patch", "reasons": ["zero patch"],
                "n_task_starts": n_starts}
    if patch_len > 200_000:
        reasons.append("oversized_patch")
        score -= 0.5
    elif patch_len < 200:
        reasons.append("trivial_patch")
        score -= 0.1

    # 4. Trajectory sanity
    if trajectory_len < 3:
        reasons.append("too_short_trajectory")
        score -= 0.3
    elif trajectory_len > 800:
        reasons.append("very_long_trajectory")
        score -= 0.2

    # 5. Too many raw prompts (signal of intra-session multi-task)
    if n_user_prompts_raw >= 20:
        reasons.append(f"many_raw_prompts_{n_user_prompts_raw}")
        score -= 0.15

    # 6. Files-changed sanity
    if files_changed >= 30:
        reasons.append(f"many_files_{files_changed}")
        score -= 0.1

    # 7. Edit tools used in trajectory (we want the agent to have actually written code)
    if edit_tool_count == 0:
        reasons.append("no_file_edits_in_traj")
        score -= 0.3

    # 8. File overlap between trajectory edits and final patch
    if 0.0 <= files_overlap_ratio < 0.3:
        reasons.append(f"low_file_overlap_{files_overlap_ratio:.2f}")
        score -= 0.2
    elif files_overlap_ratio >= 0.8:
        reasons.append("excellent_file_overlap")
        score += 0.1

    score = max(0.0, min(1.0, score))
    if score >= 0.9:
        label = "gold"
    elif score >= 0.75:
        label = "good"
    elif score >= 0.5:
        label = "ok"
    else:
        label = "low"

    return {"score": round(score, 3), "label": label, "reasons": reasons,
            "n_task_starts": n_starts}

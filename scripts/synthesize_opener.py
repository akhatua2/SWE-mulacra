"""Use gpt-5-mini to synthesize a clean opening user message per gold chunk.

The opener:
  1. Mirrors the user's style (length, tone, language, code-ref usage)
  2. Reflects their INITIAL knowledge level (not what they learned later)
  3. Captures the task goal so a simulator can plausibly drive to the commit

Output: data/swe-chat/openers_gold.jsonl (one row per chunk).
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "openers_gold.jsonl"

MODEL = "gpt-5-mini"
PATCH_PREVIEW_CHARS = None  # None = pass full patch (max ~173k chars / ~50k tokens in gold tier)
MAX_PROMPT_PREVIEW = 1500  # per individual original prompt
CONCURRENCY = 8


SYSTEM_PROMPT = """You synthesize TWO outputs per coding session for a user-simulator dataset:

(A) user_message — the opening message the USER would send to start this task, in THEIR voice
(B) hint — a complete, agent-ready task brief that fully specifies the work needed for the actual commit

OUTPUT FORMAT: A JSON object with exactly these keys:
  {"user_message": "...", "hint": "..."}

============================================================
PART A — user_message (style-matched opener)
============================================================
This will seed a user simulator that plays THIS specific user through the trajectory.

FOUR constraints, in order of importance:

A1. SCOPE MUST MATCH THE COMMIT — The user_message must describe the task that ACTUALLY GOT DONE in the commit, not a broader project. If message 1 in the trajectory was a giant plan but the commit only addressed one small part of it, the user_message must reflect ONLY that small part (in the same user style).

A2. INITIAL-KNOWLEDGE LEVEL — Reflect what the user knew AT THE START. This is a HARD CEILING.
    "The start" = the cluster of opening prompts where the user is FRAMING the task (typically the first 1-3 messages, before the agent begins investigation). Call this the "framing block."
    - The user_message must NOT contain more information than the framing block contains.
    - If the framing block was vague ("@src/", "fix this bug", "look at the todo items"), the user_message must stay equally vague. Do NOT pull in file paths, function names, or fix descriptions from the commit/patch or later prompts.
    - The commit message and patch are ONLY for understanding what task this chunk represents — they MUST NOT be used to enrich the user_message. They go into the hint.
    - If the framing block was a fully-specified plan, keep that level of specificity but do not add new spec details beyond it.
    - Test: if a piece of info appears in user_message but NOT in the framing block, you should be able to point to where the framing block implies it. If not, REMOVE that info.

A3. STYLE MIRROR — Write in this user's voice. Match:
    - Length (terse vs verbose) — match their TYPICAL message length, not the longest one
    - Tone (casual / formal / commanding / questioning)
    - Language (English / Japanese / Chinese / German / Russian / Portuguese / etc.) — use the language the user wrote in
    - Use of code references (@file paths, backticks, file extensions, /absolute/paths)
    - Whether they include error logs, command output, screenshots refs, etc.

A4. NOT A VERBATIM COPY — Don't just paste message 1. Rewrite slightly so it's coherent as a standalone opener, but stay extremely close to the user's style.

============================================================
PART B — hint (SWE-bench style task description)
============================================================
This is a SWE-bench / GitHub-issue style task description. A fresh coding agent with NO chat history but access to the codebase should be able to read this hint, locate the relevant code, and produce a patch similar to the ground-truth commit — independently, no user simulator needed.

B1. PROBLEM-FOCUSED, NOT SOLUTION-FOCUSED.
    - Describe the problem (bug symptom) or the feature request, NOT the prescribed fix.
    - Example GOOD: "Sessions still show 'awaiting model' after a model is downloaded. The count in TranscriptionViewModel doesn't consider current ModelManager availability."
    - Example BAD: "In TranscriptionViewModel.swift, change awaitingModelCount to query ModelManager.shared and return 0 when any preset is available."
    - The agent figures out the HOW. The hint gives them the WHAT and enough context to start.

B2. INCLUDE: the symptom or feature ask, the affected area (file paths, package names, function names if mentioned in context), and any reproduction or expected-behavior details that would help an agent localize.

B3. EXCLUDE: step-by-step "edit this file to do X" instructions, the diff itself, or implementation guidance.

B4. Be concise — typically 2–5 sentences. Write in clear English regardless of the user's original language.

B5. Scope strictly to the commit's actual changes — not a broader project plan.

B6. Think: "if I were filing this as a GitHub issue or a SWE-bench task, what would the description look like?" """


def build_user_prompt(prompts: list[str], commit_msg: str, files: list[str],
                     patch_preview: str, persona: str) -> str:
    """Construct the per-chunk user message for the synthesizer."""
    # Cap each prompt for context budget
    prompts_block = []
    for i, p in enumerate(prompts, 1):
        snippet = p[:MAX_PROMPT_PREVIEW]
        tail = "...(truncated)" if len(p) > MAX_PROMPT_PREVIEW else ""
        prompts_block.append(f"[message {i} ({len(p.split())} words)]:\n{snippet}{tail}")
    prompts_text = "\n\n".join(prompts_block)

    files_text = ", ".join(files[:10]) if files else "(no file list available)"
    if len(files) > 10:
        files_text += f", ...({len(files)-10} more)"

    if PATCH_PREVIEW_CHARS is None:
        patch_text = patch_preview
    else:
        patch_text = patch_preview[:PATCH_PREVIEW_CHARS]
        if len(patch_preview) > PATCH_PREVIEW_CHARS:
            patch_text += "\n...(patch truncated)"

    return f"""USER'S MESSAGES IN THIS SESSION (in order — message 1 is what they SAID FIRST):
{prompts_text}

USER PERSONA: {persona or "Unknown"}

WHAT THE EVENTUAL COMMIT ACCOMPLISHED (for grounding only — do NOT just paraphrase this):
Commit message: {commit_msg.strip().splitlines()[0] if commit_msg else "(none)"}

Files changed: {files_text}

Patch preview:
```
{patch_text}
```

Now synthesize THE FIRST MESSAGE this user would plausibly type to open this task. Anchor on message 1's style and level of detail. The simulator will use this as turn 1."""


async def synthesize_one(client: AsyncOpenAI, row: dict) -> dict:
    """Synthesize a single opener for one chunk."""
    prompts = row["all_user_prompts"]
    if prompts is None:
        prompts = []
    elif hasattr(prompts, "tolist"):
        prompts = prompts.tolist()

    files = row.get("commit_files")
    if files is None or (hasattr(files, "__len__") and len(files) == 0):
        files = []
    elif hasattr(files, "tolist"):
        files = files.tolist()

    commit_messages = row.get("commit_messages")
    if commit_messages is None or (hasattr(commit_messages, "__len__") and len(commit_messages) == 0):
        commit_messages = []
    elif hasattr(commit_messages, "tolist"):
        commit_messages = commit_messages.tolist()
    commit_msg = "\n".join(commit_messages)

    user_msg = build_user_prompt(
        prompts=prompts,
        commit_msg=commit_msg,
        files=list(files),
        patch_preview=row.get("final_patch") or "",
        persona=row.get("user_persona"),
    )

    try:
        resp = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=3000,
        )
        content = resp.choices[0].message.content.strip()
        parsed = json.loads(content)
        usage = resp.usage
        return {
            "chunk_id": row["chunk_id"],
            "user_message": parsed.get("user_message"),
            "hint": parsed.get("hint"),
            "model": MODEL,
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "status": "ok",
        }
    except Exception as e:
        return {
            "chunk_id": row["chunk_id"],
            "user_message": None,
            "hint": None,
            "error": str(e),
            "status": "error",
        }


async def run(chunks: pd.DataFrame, concurrency: int, out_path: Path,
              resume: bool) -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set")
        sys.exit(1)
    client = AsyncOpenAI(api_key=api_key)

    done_ids: set[str] = set()
    if resume and out_path.exists():
        for line in out_path.read_text().splitlines():
            try:
                obj = json.loads(line)
                done_ids.add(obj["chunk_id"])
            except Exception:
                continue
        print(f"resume: {len(done_ids):,} already done")

    todo = chunks[~chunks["chunk_id"].isin(done_ids)]
    print(f"to synthesize: {len(todo):,}")

    sem = asyncio.Semaphore(concurrency)
    total_in = 0
    total_out = 0
    n_ok = 0
    n_err = 0

    async def go(row_dict):
        async with sem:
            return await synthesize_one(client, row_dict)

    # iterate in batches so we can flush to disk
    BATCH = 50
    rows_list = todo.to_dict("records")
    with out_path.open("a", encoding="utf-8") as fout:
        for i in range(0, len(rows_list), BATCH):
            batch = rows_list[i : i + BATCH]
            results = await asyncio.gather(*(go(r) for r in batch))
            for r in results:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                if r["status"] == "ok":
                    n_ok += 1
                    total_in += r.get("input_tokens", 0)
                    total_out += r.get("output_tokens", 0)
                else:
                    n_err += 1
            fout.flush()
            done_count = i + len(batch)
            print(f"  {done_count:>5}/{len(rows_list):>5}  ok={n_ok}  err={n_err}  "
                  f"tokens: in={total_in:,} out={total_out:,}")

    # gpt-5-mini pricing: $0.25/1M input, $2/1M output (approx)
    est_cost = (total_in * 0.25 + total_out * 2.0) / 1_000_000
    print(f"\nestimated cost: ${est_cost:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    print(f"loading gold tier from chunks_unified.parquet...")
    df = pd.read_parquet(DATA / "chunks_unified.parquet")
    gold = df[df["quality_label"] == "gold"].copy()
    print(f"gold chunks: {len(gold):,}")

    if args.limit > 0:
        gold = gold.sample(args.limit, random_state=args.seed)
        print(f"sampled {len(gold):,} for pilot run")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(gold, args.concurrency, args.out, resume=not args.no_resume))
    print(f"\nwrote results to {args.out}")


if __name__ == "__main__":
    main()

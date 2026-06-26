import re
from pathlib import Path

import pandas as pd

PARQUET = Path(__file__).resolve().parent.parent / "data" / "swe-chat" / "conversations" / "train.parquet"
OUT = Path(__file__).resolve().parent.parent / "data" / "multi_task_sessions.txt"

NOISE = [
    re.compile(r"<task-notification>"),
    re.compile(r"\[OMX_TMUX_INJECT\]"),
    re.compile(r"\[OMX\]"),
    re.compile(r"^Base directory for this skill:"),
    re.compile(r"^Tool loaded\.\s*$"),
    re.compile(r"^\[Request interrupted by user"),
    re.compile(r"^<system_instruction>"),
]

# words/phrases that indicate a follow-up vs a new task
FOLLOWUP_STARTS = re.compile(
    r"^(continue|yes|no|ok|okay|thanks|great|awesome|cool|perfect|"
    r"how'?s|what'?s|why|hmm|huh|wait|hold on|stop|fix|try|use|"
    r"i meant|actually|also|and|but|then|next|go ahead|run|run it|"
    r"add|remove|change|update|show|do|please)\b",
    re.IGNORECASE,
)

# phrases that suggest a NEW task being introduced
NEW_TASK_HINTS = re.compile(
    r"\b(now (let'?s|i (want|need)|please|can you)|"
    r"next (task|let'?s|thing|i)|"
    r"unrelated|different (issue|question|task|topic)|"
    r"new (task|topic|question|issue)|"
    r"separate (question|issue|task)|"
    r"changing (gears|topics?)|"
    r"on another (note|topic)|"
    r"another (thing|task|issue)|"
    r"moving on|"
    r"let'?s (switch|move on|do something else|shift)|"
    r"shift (gears|to|our)|"
    r"forget (that|this)|"
    r"ok (now|let'?s)|"
    r"actually,? (let'?s|can|i want)|"
    r"second (task|question|issue))\b",
    re.IGNORECASE,
)


def is_noise(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return True
    head = text[:200]
    return any(p.search(head) for p in NOISE)


def strip_echoes(text: str) -> str:
    for marker in ["Called the ", "<path>", "<tool_use", "<tool_result"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    return text.strip()


def main() -> None:
    print("loading user_prompt turns...")
    df = pd.read_parquet(
        PARQUET,
        columns=["session_id", "turn_number", "turn_type", "content", "word_count", "user_id"],
        filters=[("turn_type", "==", "user_prompt")],
    )
    df["is_noise"] = df["content"].apply(is_noise)
    df = df[~df["is_noise"]].copy()
    df["typed"] = df["content"].apply(strip_echoes)
    df["typed_words"] = df["typed"].str.split().str.len().fillna(0).astype(int)
    df = df.sort_values(["session_id", "turn_number"])

    # "substantial" prompts = >=20 typed words AND doesn't start like a followup
    def is_substantial(row) -> bool:
        if row["typed_words"] < 20:
            return False
        head = row["typed"][:80].strip()
        if FOLLOWUP_STARTS.match(head):
            return False
        return True

    df["substantial"] = df.apply(is_substantial, axis=1)
    df["has_pivot_phrase"] = df["typed"].str[:200].str.contains(NEW_TASK_HINTS, na=False)

    per_sess = (
        df.groupby("session_id")
        .agg(
            n_prompts=("typed_words", "size"),
            n_substantial=("substantial", "sum"),
            n_pivots=("has_pivot_phrase", "sum"),
        )
        .reset_index()
    )
    n_sess = len(per_sess)
    print(f"\nsessions with clean prompts: {n_sess:,}")
    print(f"\ndistribution of #substantial-prompts per session:")
    print(per_sess["n_substantial"].value_counts().sort_index().head(15).to_string())
    print()

    buckets = {
        "0 substantial (all short followups)": (per_sess["n_substantial"] == 0).sum(),
        "1 substantial (single-task sessions)": (per_sess["n_substantial"] == 1).sum(),
        "2 substantial (likely 2-task)":        (per_sess["n_substantial"] == 2).sum(),
        "3-4 substantial":                       per_sess["n_substantial"].between(3, 4).sum(),
        "5+ substantial":                        (per_sess["n_substantial"] >= 5).sum(),
    }
    print("bucketed:")
    for k, v in buckets.items():
        print(f"  {k:42s} {v:>5,}  ({v/n_sess:.1%})")
    print()

    with_pivot = (per_sess["n_pivots"] >= 1).sum()
    print(f"sessions with at least one explicit pivot phrase: {with_pivot:,} ({with_pivot/n_sess:.1%})")

    # Sample some multi-task sessions to inspect
    print(f"\nsampling sessions with 3-6 substantial prompts to inspect...")
    candidates = per_sess[per_sess["n_substantial"].between(3, 6)]
    sample = candidates.sample(min(10, len(candidates)), random_state=7)

    lines = ["# Sample of sessions with 3-6 substantial prompts (multi-task candidates)\n"]
    for _, c in sample.iterrows():
        sid = c["session_id"]
        sess_df = df[(df["session_id"] == sid) & df["substantial"]].sort_values("turn_number")
        if sess_df.empty:
            continue
        lines.append("=" * 80)
        lines.append(f"SESSION {sid}  user={sess_df['user_id'].iloc[0]}")
        lines.append(f"  total clean prompts: {c['n_prompts']}  substantial: {c['n_substantial']}  pivots: {c['n_pivots']}")
        for _, r in sess_df.iterrows():
            snippet = r["typed"][:250].replace("\n", " ")
            lines.append(f"  [t{r['turn_number']:>4} | {r['typed_words']:>4}w] {snippet}")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

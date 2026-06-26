import re
from pathlib import Path

import pandas as pd

PARQUET = Path(__file__).resolve().parent.parent / "data" / "swe-chat" / "conversations" / "train.parquet"
OUT = Path(__file__).resolve().parent.parent / "data" / "first_prompts_sample.txt"

# patterns that signal a turn is NOT real user typing
NOISE_PATTERNS = [
    re.compile(r"<task-notification>"),
    re.compile(r"\[OMX_TMUX_INJECT\]"),
    re.compile(r"\[OMX\]"),
    re.compile(r"^Base directory for this skill:"),
    re.compile(r"^Tool loaded\.\s*$"),
    re.compile(r"^\[Request interrupted by user"),
    re.compile(r"<bash-input>"),
    re.compile(r"^<command-name>"),
    re.compile(r"<local-command-stdout>"),
]


def is_noise(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return True
    head = text[:200]
    return any(p.search(head) for p in NOISE_PATTERNS)


def strip_tool_echoes(text: str) -> str:
    for marker in ["Called the ", "<path>", "<tool_use", "<tool_result"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    return text.strip()


def main() -> None:
    print("loading user_prompt turns only...")
    df = pd.read_parquet(
        PARQUET,
        columns=["session_id", "turn_number", "turn_type", "role", "content", "word_count", "user_id"],
        filters=[("turn_type", "==", "user_prompt")],
    )
    print(f"  got {len(df):,} user_prompt rows across {df['session_id'].nunique():,} sessions")

    # for each session, get earliest user_prompt
    first = df.sort_values("turn_number").groupby("session_id").first().reset_index()
    print(f"  one first-prompt per session: {len(first):,}")

    first["is_noise"] = first["content"].apply(is_noise)
    print(f"\nfirst-prompt classification:")
    print(f"  noise/injected: {first['is_noise'].sum():,} ({first['is_noise'].mean():.1%})")
    print(f"  real-looking:   {(~first['is_noise']).sum():,} ({(~first['is_noise']).mean():.1%})")

    real = first[~first["is_noise"]].copy()
    real["typed"] = real["content"].apply(strip_tool_echoes)
    real["typed_words"] = real["typed"].str.split().str.len().fillna(0).astype(int)

    print("\nword count distribution of *typed portion* of real first prompts:")
    print(real["typed_words"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(1).to_string())

    very_short = (real["typed_words"] <= 5).sum()
    print(f"\nvery short (<=5 words typed): {very_short:,} ({very_short/len(real):.1%})")

    # sample 40 across different word-count buckets
    print(f"\nwriting {OUT}")
    out_lines = ["# Random sample of first user prompts per session (typed portion only, noise removed)\n"]
    sampled = real.sample(min(60, len(real)), random_state=42).sort_values("typed_words")
    for _, row in sampled.iterrows():
        snippet = row["typed"][:300].replace("\n", " ")
        out_lines.append(f"[{row['typed_words']:>4}w | {row['user_id']:>20}] {snippet}")
    OUT.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"  wrote {len(sampled)} samples")


if __name__ == "__main__":
    main()

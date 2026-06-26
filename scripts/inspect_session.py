import argparse
import re
from pathlib import Path

import pandas as pd

PARQUET = Path(__file__).resolve().parent.parent / "data" / "swe-chat" / "conversations" / "train.parquet"

COLS = ["session_id", "turn_number", "role", "turn_type", "content", "word_count", "user_id", "repo_id"]


def strip_tool_echoes(text: str) -> str:
    """Heuristic: cut off the part of a user_prompt that's pasted tool output / file content."""
    if not isinstance(text, str):
        return ""
    # The actual typed prompt is before the first "Called the ..." or first <path>/<tool_use
    for marker in ["Called the ", "<path>", "<tool_use"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    return text.strip()


def pick_session(df_user: pd.DataFrame, mode: str) -> str:
    by_session = (
        df_user[df_user["turn_type"] == "user_prompt"]
        .groupby("session_id")
        .size()
        .sort_values(ascending=False)
    )
    if mode == "most_prompts":
        return by_session.index[0]
    if mode == "median_prompts":
        return by_session.index[len(by_session) // 2]
    if mode == "fewest_prompts":
        return by_session.index[-1]
    raise ValueError(mode)


def inspect(user_id: str, mode: str = "most_prompts") -> str:
    df = pd.read_parquet(PARQUET, columns=COLS, filters=[("user_id", "==", user_id)])
    session_id = pick_session(df, mode)
    sess = df[df["session_id"] == session_id].sort_values("turn_number")

    prompts = sess[sess["turn_type"] == "user_prompt"]
    asst_resps = sess[sess["turn_type"] == "assistant_response"]
    tool_uses = sess[sess["turn_type"] == "tool_use"]

    out = []
    out.append(f"### USER: {user_id}  |  SESSION: {session_id}")
    out.append(f"repo: {sess['repo_id'].iloc[0]}")
    out.append(
        f"turns: {len(sess)} total | "
        f"{len(prompts)} user_prompts | {len(asst_resps)} assistant_responses | {len(tool_uses)} tool_use"
    )
    out.append("")
    out.append("--- USER PROMPTS (typed text only, tool echoes stripped) ---")
    for _, row in prompts.iterrows():
        stripped = strip_tool_echoes(row["content"])
        snippet = stripped[:400].replace("\n", " ")
        if len(stripped) > 400:
            snippet += "..."
        out.append(f"[t{row['turn_number']:>3} | {row['word_count']:>5}w] {snippet}")
    out.append("")
    if len(asst_resps):
        last = asst_resps.iloc[-1]
        out.append(f"--- FINAL ASSISTANT RESPONSE (turn {last['turn_number']}, {last['word_count']} words) ---")
        c = (last["content"] or "")[:1200]
        out.append(c + ("..." if len(last["content"] or "") > 1200 else ""))
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", nargs="+", required=True)
    ap.add_argument("--mode", default="most_prompts", choices=["most_prompts", "median_prompts", "fewest_prompts"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    parts = []
    for u in args.users:
        print(f"inspecting {u} ({args.mode})...")
        parts.append(inspect(u, args.mode))
        parts.append("\n" + "=" * 80 + "\n")

    text = "\n".join(parts)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()

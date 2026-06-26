import argparse
from pathlib import Path

import pandas as pd

PARQUET = Path(__file__).resolve().parent.parent / "data" / "swe-chat" / "conversations" / "train.parquet"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

COLS = [
    "session_id", "turn_number", "role", "turn_type", "is_conversational",
    "content", "timestamp", "word_count", "user_id", "repo_id",
]


def format_session(sess_df: pd.DataFrame, session_id: str) -> str:
    lines = [
        "=" * 80,
        f"SESSION: {session_id}",
        f"repo:    {sess_df['repo_id'].iloc[0]}",
        f"started: {sess_df['timestamp'].min()}",
        f"ended:   {sess_df['timestamp'].max()}",
        f"turns shown: {len(sess_df)}",
        "=" * 80,
        "",
    ]
    for _, row in sess_df.iterrows():
        ts = row["timestamp"]
        lines.append(f"--- [{row['role']} / {row['turn_type']}] turn {row['turn_number']} @ {ts} ({row['word_count']} words) ---")
        content = row["content"] if isinstance(row["content"], str) else ""
        lines.append(content)
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="savekirk")
    ap.add_argument("--n-sessions", type=int, default=5)
    ap.add_argument("--out", default=None, help="output .txt path (default: data/<user>_trajectories.txt)")
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else OUT_DIR / f"{args.user}_trajectories.txt"

    print(f"loading parquet (filtering to user={args.user})...")
    df = pd.read_parquet(PARQUET, columns=COLS, filters=[("user_id", "==", args.user)])
    print(f"  got {len(df):,} rows across {df['session_id'].nunique():,} sessions")

    # keep only conversational user/assistant turns
    keep = df[df["role"].isin(["user", "assistant"]) & (df["is_conversational"] == True)].copy()
    print(f"  {len(keep):,} conversational user/assistant turns")

    # pick sessions: longest by user-message char count, plus a couple short ones
    sess_sizes = (
        keep[keep["role"] == "user"]
        .groupby("session_id")["content"]
        .apply(lambda s: sum(len(x) for x in s if isinstance(x, str)))
        .sort_values(ascending=False)
    )
    if len(sess_sizes) == 0:
        print("no conversational user turns for this user")
        return

    n = args.n_sessions
    # mix: longest few + shortest one for contrast
    top = sess_sizes.head(max(1, n - 1)).index.tolist()
    bottom = [sess_sizes.index[-1]] if len(sess_sizes) > 1 else []
    chosen = top + [s for s in bottom if s not in top]
    chosen = chosen[:n]
    print(f"  dumping {len(chosen)} sessions to {out_path}")

    parts = [
        f"USER: {args.user}",
        f"sessions in dataset: {df['session_id'].nunique()}",
        f"conversational user msgs (total): {(keep['role'] == 'user').sum()}",
        f"sessions dumped: {len(chosen)} (largest by user-content chars + 1 smallest)",
        "",
    ]
    for sid in chosen:
        sess_df = keep[keep["session_id"] == sid].sort_values("turn_number")
        parts.append(format_session(sess_df, sid))

    out_path.write_text("\n".join(parts), encoding="utf-8")
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

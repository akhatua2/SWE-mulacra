from pathlib import Path

import pandas as pd

PARQUET = Path(__file__).resolve().parent.parent / "data" / "swe-chat" / "conversations" / "train.parquet"

COLS = ["user_id", "session_id", "role", "turn_type", "is_conversational", "char_count", "word_count"]


def main() -> None:
    df = pd.read_parquet(PARQUET, columns=COLS)
    print(f"total rows: {len(df):,}\n")

    print("== role value counts ==")
    print(df["role"].value_counts(dropna=False).to_string())
    print()

    print("== turn_type value counts (top 15) ==")
    print(df["turn_type"].value_counts(dropna=False).head(15).to_string())
    print()

    user_msgs = df[(df["role"] == "user") & (df["is_conversational"] == True)]
    print(f"== conversational user messages: {len(user_msgs):,} ==")
    print(f"== user messages incl. non-conversational: {(df['role'] == 'user').sum():,} ==\n")

    n_users = df["user_id"].nunique()
    n_sessions = df["session_id"].nunique()
    print(f"unique users:    {n_users:,}")
    print(f"unique sessions: {n_sessions:,}\n")

    per_user = (
        user_msgs.groupby("user_id")
        .agg(
            user_msgs=("role", "size"),
            sessions=("session_id", "nunique"),
            total_chars=("char_count", "sum"),
            total_words=("word_count", "sum"),
        )
        .sort_values("user_msgs", ascending=False)
    )
    per_user["chars_per_msg"] = (per_user["total_chars"] / per_user["user_msgs"]).round(1)
    per_user["words_per_msg"] = (per_user["total_words"] / per_user["user_msgs"]).round(1)

    print(f"users with >=1 user message: {len(per_user):,}\n")

    print("== distribution of user messages per user ==")
    print(per_user["user_msgs"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).round(1).to_string())
    print()

    print("== top 15 most engaged users (by # user messages) ==")
    print(per_user.head(15).to_string())
    print()

    print("== 15 lowest-engagement users (>=1 msg) ==")
    print(per_user.tail(15).to_string())
    print()

    # ------- per-session metrics, averaged per user -------
    print("=" * 70)
    print("PER-SESSION METRICS (averaged across each user's sessions)")
    print("=" * 70)

    per_session = (
        user_msgs.groupby(["user_id", "session_id"])
        .agg(
            msgs=("role", "size"),
            words=("word_count", "sum"),
            chars=("char_count", "sum"),
        )
    )
    per_session["words_per_msg"] = per_session["words"] / per_session["msgs"]

    per_user_sess = (
        per_session.groupby("user_id")
        .agg(
            n_sessions=("msgs", "size"),
            total_msgs=("msgs", "sum"),
            avg_msgs_per_sess=("msgs", "mean"),
            med_msgs_per_sess=("msgs", "median"),
            avg_words_per_msg=("words_per_msg", "mean"),
            med_words_per_msg=("words_per_msg", "median"),
        )
        .round(1)
    )
    # vibe score: many short msgs per session = vibey
    per_user_sess["vibe_score"] = (
        per_user_sess["avg_msgs_per_sess"] / per_user_sess["avg_words_per_msg"].clip(lower=1)
    ).round(2)

    # filter to users with enough signal
    meaningful = per_user_sess[(per_user_sess["n_sessions"] >= 3) & (per_user_sess["total_msgs"] >= 20)]
    print(f"\nfiltered to users with >=3 sessions AND >=20 user msgs: {len(meaningful):,} users\n")

    print("== TOP 15 VIBE CODERS (high msgs/session, low words/msg) ==")
    print(meaningful.sort_values("vibe_score", ascending=False).head(15).to_string())
    print()

    print("== TOP 15 DELIBERATE (low vibe_score: few, long messages) ==")
    print(meaningful.sort_values("vibe_score", ascending=True).head(15).to_string())
    print()

    print("== TOP 15 by avg messages per session (chatty sessions) ==")
    print(meaningful.sort_values("avg_msgs_per_sess", ascending=False).head(15).to_string())
    print()

    print("== TOP 15 by avg words per message (verbose prompters) ==")
    print(meaningful.sort_values("avg_words_per_msg", ascending=False).head(15).to_string())
    print()

    print("== distribution of vibe_score across all qualifying users ==")
    print(meaningful["vibe_score"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95]).round(2).to_string())


if __name__ == "__main__":
    main()

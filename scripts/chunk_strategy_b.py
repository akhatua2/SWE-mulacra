"""Strategy B: each chunk = 1 commit. Slice session by commit timestamp.

Each chunk = (commit, the slice of session turns from previous-commit-time
to this-commit-time). Only handles single-session checkpoints.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "chunks_strategy_b.parquet"

CONV_COLS = ["session_id", "turn_number", "role", "turn_type", "content",
             "tool_name", "file_path", "timestamp"]

KEEP_TYPES = {"user_prompt", "assistant_response", "assistant_thinking",
              "tool_use", "tool_result", "summary"}

NOISE = [
    re.compile(r"<task-notification>"),
    re.compile(r"\[OMX_TMUX_INJECT\]"),
    re.compile(r"\[OMX\]"),
    re.compile(r"^Base directory for this skill:"),
    re.compile(r"^Tool loaded\.\s*$"),
    re.compile(r"^\[Request interrupted by user"),
    re.compile(r"^<system_instruction>"),
    re.compile(r"^This session is being continued from a previous conversation"),
    re.compile(r"^<local-command-caveat>"),
]


def is_noise_prompt(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return True
    head = text[:300]
    return any(p.search(head) for p in NOISE)


def strip_tool_echo(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for marker in ["\nCalled the ", "\n<path>", "\n<tool_use", "\n<tool_result"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    return text.strip()


def fill_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing timestamps by interpolating from neighbors (by turn_number)."""
    df = df.sort_values("turn_number").copy()
    # Forward-fill then backward-fill on timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["timestamp"] = df["timestamp"].ffill().bfill()
    return df


def main() -> None:
    print("loading metadata...")
    sessions = pd.read_parquet(DATA / "sessions/train.parquet")
    checkpoints = pd.read_parquet(DATA / "checkpoints/train.parquet",
                                  columns=["checkpoint_pk", "commit_count", "session_count", "session_pks"])
    logs = pd.read_parquet(DATA / "session_logs/train.parquet", columns=["session_id", "context_md"])
    commits = pd.read_parquet(
        DATA / "commits/train.parquet",
        columns=["commit_sha", "checkpoint_pk", "commit_index", "commit_message", "patch",
                 "files_changed_count", "total_additions", "total_deletions",
                 "agent_changes", "file_attribution", "status", "author_date", "branch"],
    )
    repos = pd.read_parquet(DATA / "repositories/train.parquet",
                            columns=["repo_id", "url", "license_type"])

    # Filter to single-session checkpoints with valid commits
    cp_single = checkpoints[(checkpoints["session_count"] == 1) & (checkpoints["commit_count"] >= 1)].copy()
    cp_single["session_id"] = cp_single["session_pks"].apply(
        lambda s: json.loads(s)[0] if isinstance(s, str) and s else None
    )
    print(f"single-session committed checkpoints: {len(cp_single):,}")

    cp_to_session = dict(zip(cp_single["checkpoint_pk"], cp_single["session_id"]))

    # Filter commits to those in our checkpoint pool, status=ok, with author_date
    valid_commits = commits[
        (commits["status"] == "ok")
        & (commits["checkpoint_pk"].isin(set(cp_single["checkpoint_pk"])))
        & (commits["author_date"].notna())
    ].copy()
    valid_commits["session_id"] = valid_commits["checkpoint_pk"].map(cp_to_session)
    print(f"valid commits in pool with timestamps: {len(valid_commits):,}")

    # session metadata
    sess_meta = sessions[["session_id", "prompt_count", "duration_seconds", "user_persona",
                          "session_success", "agent_percentage", "tool_call_count",
                          "turn_count", "branch", "repo_id", "user_id"]].rename(
        columns={"branch": "session_branch", "user_id": "session_user_id"}
    )
    sess_meta_dict = sess_meta.set_index("session_id").to_dict("index")

    repos_dict = dict(zip(repos["repo_id"], repos["url"]))

    print("loading conversations...")
    conv = pd.read_parquet(DATA / "conversations/train.parquet", columns=CONV_COLS)
    sessions_with_commits = set(valid_commits["session_id"])
    conv = conv[conv["session_id"].isin(sessions_with_commits)]
    print(f"conversation rows for relevant sessions: {len(conv):,}")

    print("preparing per-session conversation slices...")
    sess_to_conv: dict[str, pd.DataFrame] = {}
    for sid, sub in conv.groupby("session_id"):
        sess_to_conv[sid] = fill_timestamps(sub)

    # Group commits by session, sort by author_date
    print("building chunks...")
    chunks = []
    skipped = {"no_conv": 0, "no_prompts": 0, "no_traj": 0, "empty_window": 0}

    grouped = valid_commits.sort_values(["session_id", "author_date"]).groupby("session_id")
    for sid, sess_commits in grouped:
        conv_df = sess_to_conv.get(sid)
        if conv_df is None or len(conv_df) == 0:
            skipped["no_conv"] += len(sess_commits)
            continue

        # Filter conv_df to keep useful turn types
        useful = conv_df[conv_df["turn_type"].isin(KEEP_TYPES)].copy()
        if useful.empty:
            skipped["no_traj"] += len(sess_commits)
            continue

        sess_meta_row = sess_meta_dict.get(sid, {})
        repo_id = sess_meta_row.get("repo_id")

        sess_commits = sess_commits.sort_values("author_date").reset_index(drop=True)
        prev_time = pd.Timestamp("1970-01-01", tz="UTC")

        for cidx, commit_row in sess_commits.iterrows():
            cur_time = commit_row["author_date"]
            # Use a half-open interval: (prev_time, cur_time]
            window = useful[(useful["timestamp"] > prev_time) & (useful["timestamp"] <= cur_time)]
            if window.empty:
                # No turns in this commit's window — happens if commits are made
                # in bulk after all chat. Fall back to attaching to previous chunk?
                # For now: skip and note.
                skipped["empty_window"] += 1
                prev_time = cur_time
                continue

            # Extract user prompts
            up_rows = window[window["turn_type"] == "user_prompt"]
            prompts = []
            for _, r in up_rows.iterrows():
                if is_noise_prompt(r["content"]):
                    continue
                t = strip_tool_echo(r["content"])
                if t:
                    prompts.append(t)

            if not prompts:
                skipped["no_prompts"] += 1
                prev_time = cur_time
                continue

            traj = [{
                "turn_number": int(r["turn_number"]),
                "role": r.get("role") if isinstance(r.get("role"), str) else None,
                "turn_type": r["turn_type"],
                "content": r.get("content") if isinstance(r.get("content"), str) else "",
                "tool_name": r.get("tool_name") if isinstance(r.get("tool_name"), str) else None,
                "file_path": r.get("file_path") if isinstance(r.get("file_path"), str) else None,
                "timestamp": str(r["timestamp"]) if pd.notna(r["timestamp"]) else None,
            } for _, r in window.iterrows()]

            chunks.append({
                "chunk_id": f"B:{commit_row['commit_sha']}",
                "strategy": "B_commit_as_chunk",
                "session_id": sid,
                "checkpoint_pk": commit_row["checkpoint_pk"],
                "commit_sha": commit_row["commit_sha"],
                "commit_index_in_session": int(cidx),
                "total_commits_in_session": len(sess_commits),
                "repo_id": repo_id,
                "repo_url": repos_dict.get(repo_id),
                "user_id": sess_meta_row.get("session_user_id"),
                "user_persona": sess_meta_row.get("user_persona"),
                "session_success": sess_meta_row.get("session_success"),
                "starting_prompt": prompts[0],
                "all_user_prompts": prompts,
                "n_user_prompts": len(prompts),
                "trajectory": traj,
                "trajectory_len": len(traj),
                "final_patch": commit_row["patch"] or "",
                "patch_len_chars": len(commit_row["patch"] or ""),
                "patch_additions": int(commit_row.get("total_additions") or 0),
                "patch_deletions": int(commit_row.get("total_deletions") or 0),
                "files_changed_count": int(commit_row.get("files_changed_count") or 0),
                "commit_message": commit_row["commit_message"] or "",
                "commit_author_date": str(commit_row["author_date"]),
                "branch": commit_row.get("branch") or "",
                "workspace_repo_url": repos_dict.get(repo_id),
                "workspace_base_sha_hint": f"{commit_row['commit_sha']}^",
                "workspace_commit_sha": commit_row["commit_sha"],
                "window_start": str(prev_time),
                "window_end": str(cur_time),
            })
            prev_time = cur_time

    print(f"\nbuilt {len(chunks):,} chunks")
    print(f"skipped: {skipped}")

    df_out = pd.DataFrame(chunks)
    df_out.to_parquet(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n=== strategy B chunk summary ===")
    print(f"chunks:             {len(df_out):,}")
    print(f"unique sessions:    {df_out['session_id'].nunique():,}")
    print(f"unique repos:       {df_out['repo_id'].nunique():,}")
    print(f"unique users:       {df_out['user_id'].nunique():,}")
    print(f"\nn_user_prompts per chunk distribution:")
    print(df_out["n_user_prompts"].describe(percentiles=[.5,.75,.9]).round(1).to_string())
    print(f"\npatch_len_chars distribution:")
    print(df_out["patch_len_chars"].describe(percentiles=[.5,.75,.9,.95]).round(0).to_string())
    print(f"\ntrajectory_len distribution:")
    print(df_out["trajectory_len"].describe(percentiles=[.5,.75,.9,.95]).round(0).to_string())
    print(f"\ncommits-per-session distribution (within chunks):")
    print(df_out["total_commits_in_session"].value_counts().sort_index().head(10).to_string())


if __name__ == "__main__":
    main()

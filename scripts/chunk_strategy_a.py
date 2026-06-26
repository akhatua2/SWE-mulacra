"""Strategy A: each chunk = 1 checkpoint, restricted to single-session checkpoints with >=1 commit.

Output a parquet of (chunk_id, prompt, trajectory, final_patch, workspace) tuples.
"""
import json
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "chunks_strategy_a.parquet"
CONV_COLS = ["session_id", "turn_number", "role", "turn_type", "content", "tool_name",
             "tool_input_json", "file_path", "is_conversational", "word_count", "timestamp"]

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
    """Remove the tool-output portion that follows the user's typed text."""
    if not isinstance(text, str):
        return ""
    for marker in ["\nCalled the ", "\n<path>", "\n<tool_use", "\n<tool_result"]:
        if marker in text:
            text = text.split(marker)[0]
            break
    return text.strip()


def extract_prompts_from_context_md(md: str) -> list[str]:
    """Parse context_md into individual prompts."""
    if not isinstance(md, str) or not md.strip():
        return []
    # split on "### Prompt N" headers
    parts = re.split(r"^###\s+Prompt\s+\d+\s*$", md, flags=re.MULTILINE)
    prompts = []
    for p in parts[1:]:
        # drop leading/trailing whitespace and any "--- CONVERSATION ---" artifacts
        cleaned = p.strip()
        # If a "--- CONVERSATION ---" block appears, take only the User#0 user text
        if "--- CONVERSATION ---" in cleaned:
            m = re.search(r"### User#\d+:\s*(.+?)(?=### Assistant#|\Z)", cleaned, re.DOTALL)
            if m:
                cleaned = m.group(1).strip()
            else:
                cleaned = ""
        if cleaned:
            prompts.append(cleaned)
    return prompts


def extract_prompts_from_conversations(conv_df: pd.DataFrame) -> list[str]:
    """Fallback: pull user_prompt turns from conversations and clean."""
    up = conv_df[conv_df["turn_type"] == "user_prompt"].sort_values("turn_number")
    out = []
    for _, row in up.iterrows():
        content = row["content"]
        if is_noise_prompt(content):
            continue
        typed = strip_tool_echo(content)
        if typed:
            out.append(typed)
    return out


def build_trajectory(conv_df: pd.DataFrame) -> list[dict]:
    """Return a list of trajectory steps (turns) ordered by turn_number.

    Keeps: user_prompt, assistant_response, assistant_thinking, tool_use, tool_result, summary.
    Drops: progress, queue_operation, file_snapshot, system_event, system_injected, metadata roles.
    """
    keep_types = {"user_prompt", "assistant_response", "assistant_thinking",
                  "tool_use", "tool_result", "summary"}
    rows = conv_df[conv_df["turn_type"].isin(keep_types)].sort_values("turn_number")
    traj = []
    for _, r in rows.iterrows():
        ts = r.get("timestamp")
        traj.append({
            "turn_number": int(r["turn_number"]),
            "role": r.get("role") if isinstance(r.get("role"), str) else None,
            "turn_type": r["turn_type"],
            "content": r.get("content") if isinstance(r.get("content"), str) else "",
            "tool_name": r.get("tool_name") if isinstance(r.get("tool_name"), str) else None,
            "file_path": r.get("file_path") if isinstance(r.get("file_path"), str) else None,
            "timestamp": str(ts) if ts is not None and pd.notna(ts) else None,
        })
    return traj


def main() -> None:
    print("loading metadata tables...")
    sessions = pd.read_parquet(DATA / "sessions/train.parquet")
    checkpoints = pd.read_parquet(DATA / "checkpoints/train.parquet")
    logs = pd.read_parquet(DATA / "session_logs/train.parquet", columns=["session_id", "context_md"])
    commits = pd.read_parquet(
        DATA / "commits/train.parquet",
        columns=["commit_sha", "checkpoint_pk", "commit_index", "commit_message", "patch",
                 "numstat", "files_changed_count", "total_additions", "total_deletions",
                 "is_agent_author", "agent_changes", "file_attribution", "status",
                 "author_date", "branch"],
    )
    repos = pd.read_parquet(DATA / "repositories/train.parquet",
                            columns=["repo_id", "url", "license_type", "repo_type_domain",
                                     "repo_type_audience"])

    # Strategy A1 (strict): checkpoint has commits, single session, AND that session has only ONE such checkpoint
    valid_commits = commits[commits["status"] == "ok"]
    cp_filter = (checkpoints["commit_count"] >= 1) & (checkpoints["session_count"] == 1)
    cp_subset = checkpoints[cp_filter].copy()

    # Extract the single session for each checkpoint
    cp_subset["_sole_session"] = cp_subset["session_pks"].apply(
        lambda s: json.loads(s)[0] if isinstance(s, str) and s else None
    )
    # Count how many committed-checkpoints each session has
    sessions_cp_counts = cp_subset.groupby("_sole_session").size()
    single_cp_sessions = set(sessions_cp_counts[sessions_cp_counts == 1].index)
    cp_subset = cp_subset[cp_subset["_sole_session"].isin(single_cp_sessions)]
    print(f"  after restricting to sessions with exactly 1 committed checkpoint: {len(cp_subset):,}")

    # Now drop collision columns before joins
    cp_subset = cp_subset.drop(columns=["commit_shas", "files_touched", "_sole_session"])
    print(f"\ncheckpoint pool (commit_count>=1, session_count==1): {len(cp_subset):,}")

    # ensure commits exist
    valid_pks = set(valid_commits["checkpoint_pk"])
    cp_subset = cp_subset[cp_subset["checkpoint_pk"].isin(valid_pks)]
    print(f"after dropping checkpoints with no valid commits: {len(cp_subset):,}")

    cp_subset["session_id"] = cp_subset["session_pks"].apply(
        lambda s: json.loads(s)[0] if isinstance(s, str) and s else None
    )

    # join in session metadata
    sess_meta = sessions[["session_id", "prompt_count", "duration_seconds", "user_persona",
                          "session_success", "agent_percentage", "tool_call_count",
                          "turn_count", "branch", "agent",
                          "files_touched", "user_id"]].rename(
        columns={"branch": "session_branch", "agent": "session_agent",
                 "files_touched": "session_files_touched",
                 "user_id": "session_user_id"}
    )
    cp_subset = cp_subset.merge(sess_meta, on="session_id", how="left")

    # join in context_md
    cp_subset = cp_subset.merge(logs, on="session_id", how="left")

    # join repo url
    cp_subset = cp_subset.merge(repos.rename(columns={"url": "repo_url"}), on="repo_id", how="left")

    # join commits (multiple per checkpoint) — group commits per checkpoint
    commits_grouped = (
        valid_commits.sort_values(["checkpoint_pk", "commit_index"])
        .groupby("checkpoint_pk")
        .agg(
            commit_shas=("commit_sha", list),
            commit_messages=("commit_message", list),
            patches=("patch", list),
            agent_changes_list=("agent_changes", list),
            file_attributions=("file_attribution", list),
            total_additions_chk=("total_additions", "sum"),
            total_deletions_chk=("total_deletions", "sum"),
            first_commit_date=("author_date", "min"),
        )
        .reset_index()
    )
    cp_subset = cp_subset.merge(commits_grouped, on="checkpoint_pk", how="left")

    print(f"\nafter joins: {len(cp_subset):,} candidate chunks")

    # Build chunks
    print("\nloading conversations (this takes a sec)...")
    conv = pd.read_parquet(DATA / "conversations/train.parquet", columns=CONV_COLS)
    print(f"conversations rows: {len(conv):,}")

    sess_to_conv: dict[str, pd.DataFrame] = {}
    for sid, sub in conv.groupby("session_id"):
        sess_to_conv[sid] = sub

    print("building chunks...")
    chunks = []
    skipped = {"empty_prompts": 0, "no_traj": 0, "no_commit": 0}
    for _, row in cp_subset.iterrows():
        sid = row["session_id"]
        conv_df = sess_to_conv.get(sid)
        if conv_df is None or len(conv_df) == 0:
            skipped["no_traj"] += 1
            continue

        # prompts: prefer context_md; fall back to conversations
        prompts = extract_prompts_from_context_md(row.get("context_md", "") or "")
        if not prompts:
            prompts = extract_prompts_from_conversations(conv_df)
        if not prompts:
            skipped["empty_prompts"] += 1
            continue

        traj = build_trajectory(conv_df)
        if not traj:
            skipped["no_traj"] += 1
            continue

        commit_shas = row.get("commit_shas") or []
        patches = row.get("patches") or []
        if not commit_shas:
            skipped["no_commit"] += 1
            continue

        final_patch = "\n\n".join(p for p in patches if isinstance(p, str))
        chunks.append({
            "chunk_id": f"A:{row['checkpoint_pk']}",
            "strategy": "A_checkpoint_as_chunk",
            "session_id": sid,
            "checkpoint_pk": row["checkpoint_pk"],
            "repo_id": row["repo_id"],
            "repo_url": row.get("repo_url"),
            "user_id": row.get("session_user_id"),
            "user_persona": row.get("user_persona"),
            "session_success": row.get("session_success"),
            "duration_seconds": row.get("duration_seconds"),
            "prompt_count_meta": row.get("prompt_count"),
            # the (prompt, traj, patch, workspace) tuple:
            "starting_prompt": prompts[0],
            "all_user_prompts": prompts,
            "n_user_prompts": len(prompts),
            "trajectory": traj,
            "trajectory_len": len(traj),
            "final_patch": final_patch,
            "patch_len_chars": len(final_patch),
            "patch_additions": int(row.get("total_additions_chk") or 0),
            "patch_deletions": int(row.get("total_deletions_chk") or 0),
            "files_changed": row.get("session_files_touched"),
            "files_changed_count": int(row.get("files_touched_count") or 0) if pd.notna(row.get("files_touched_count")) else 0,
            "commit_shas": commit_shas,
            "commit_messages": row.get("commit_messages") or [],
            "branch": row.get("session_branch") or "",
            "workspace_repo_url": row.get("repo_url"),
            "workspace_base_sha_hint": f"{commit_shas[0]}^" if commit_shas else None,
            "workspace_first_commit_sha": commit_shas[0] if commit_shas else None,
            "workspace_last_commit_sha": commit_shas[-1] if commit_shas else None,
        })

    print(f"\nbuilt {len(chunks):,} chunks")
    print(f"skipped: {skipped}")

    df_out = pd.DataFrame(chunks)
    df_out.to_parquet(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")

    # Quick summary
    print("\n=== strategy A chunk summary ===")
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


if __name__ == "__main__":
    main()

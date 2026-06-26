"""Unified chunker: picks the best strategy per session and scores with proper quality.

Strategy selection per session:
  1. If session has exactly 1 committed checkpoint → ONE chunk (whole session)
  2. If session has multiple committed checkpoints → per-commit time-sliced chunks
For each chunk we compute:
  - file overlap between trajectory edits and final patch
  - quality score (gold/good/ok/low)
"""
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_lib import (clean_prompt, extract_prompts_from_context_md,
                       is_task_start, is_substantial, score_chunk)

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "chunks_unified.parquet"

CONV_COLS = ["session_id", "turn_number", "role", "turn_type", "content",
             "tool_name", "tool_input_json", "file_path", "timestamp"]

KEEP_TYPES = {"user_prompt", "assistant_response", "assistant_thinking",
              "tool_use", "tool_result", "summary"}

EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "Update"}


def get_file_path(row) -> str | None:
    fp = row.get("file_path")
    if isinstance(fp, str) and fp:
        return fp
    js = row.get("tool_input_json")
    if isinstance(js, str) and js:
        try:
            d = json.loads(js)
            return d.get("file_path") or d.get("notebook_path") or None
        except Exception:
            return None
    return None


def parse_commit_files(text):
    if not isinstance(text, str):
        return set()
    files = set()
    for line in text.strip().split("\n"):
        parts = line.split("\t")
        if len(parts) >= 2:
            files.add(parts[-1])
    return files


def file_overlap_ratio(edited_paths: set[str], commit_files: set[str]) -> float:
    """How many commit files are reflected in trajectory edits."""
    if not commit_files:
        return 0.0
    matched = 0
    edit_basenames = set(p.split("/")[-1] for p in edited_paths if "/" in p or p)
    for cf in commit_files:
        cf_norm = cf.lstrip("./")
        found = False
        for ep in edited_paths:
            ep_norm = ep.replace("\\", "/")
            if ep_norm.endswith("/" + cf_norm) or ep_norm == cf_norm:
                found = True
                break
        if not found and cf.split("/")[-1] in edit_basenames:
            found = True
        if found:
            matched += 1
    return matched / max(len(commit_files), 1)


def build_traj_record(window: pd.DataFrame) -> tuple[list[dict], set[str], int]:
    """Build a trajectory list plus edited-files set plus edit-tool-call count."""
    edited = set()
    edit_count = 0
    traj = []
    for _, r in window.iterrows():
        tn = r.get("turn_name") if "turn_name" in r else None
        tt = r["turn_type"]
        if tt == "tool_use" and isinstance(r.get("tool_name"), str) and r["tool_name"] in EDIT_TOOLS:
            edit_count += 1
            fp = get_file_path(r)
            if fp:
                edited.add(fp)
        traj.append({
            "turn_number": int(r["turn_number"]),
            "role": r.get("role") if isinstance(r.get("role"), str) else None,
            "turn_type": tt,
            "content": r.get("content") if isinstance(r.get("content"), str) else "",
            "tool_name": r.get("tool_name") if isinstance(r.get("tool_name"), str) else None,
            "file_path": r.get("file_path") if isinstance(r.get("file_path"), str) else None,
            "timestamp": str(r["timestamp"]) if pd.notna(r["timestamp"]) else None,
        })
    return traj, edited, edit_count


def main() -> None:
    print("loading metadata...")
    sessions = pd.read_parquet(DATA / "sessions/train.parquet")
    checkpoints = pd.read_parquet(DATA / "checkpoints/train.parquet",
                                  columns=["checkpoint_pk", "commit_count", "session_count", "session_pks"])
    logs = pd.read_parquet(DATA / "session_logs/train.parquet", columns=["session_id", "context_md"])
    commits = pd.read_parquet(
        DATA / "commits/train.parquet",
        columns=["commit_sha", "checkpoint_pk", "commit_index", "commit_message", "patch",
                 "files_changed", "files_changed_count", "total_additions", "total_deletions",
                 "status", "author_date", "branch"],
    )
    repos = pd.read_parquet(DATA / "repositories/train.parquet", columns=["repo_id", "url"])
    repos_dict = dict(zip(repos["repo_id"], repos["url"]))

    # Single-session committed checkpoints
    cp_single = checkpoints[(checkpoints["session_count"] == 1) & (checkpoints["commit_count"] >= 1)].copy()
    cp_single["session_id"] = cp_single["session_pks"].apply(
        lambda s: json.loads(s)[0] if isinstance(s, str) and s else None
    )
    cp_to_session = dict(zip(cp_single["checkpoint_pk"], cp_single["session_id"]))

    valid_commits = commits[
        (commits["status"] == "ok")
        & (commits["checkpoint_pk"].isin(set(cp_single["checkpoint_pk"])))
        & (commits["author_date"].notna())
    ].copy()
    valid_commits["session_id"] = valid_commits["checkpoint_pk"].map(cp_to_session)
    valid_commits["files_set"] = valid_commits["files_changed"].apply(parse_commit_files)
    print(f"valid commits in pool: {len(valid_commits):,}")

    # Group: # of committed checkpoints per session
    cps_per_sess = cp_single.groupby("session_id").size()
    sessions_one_cp = set(cps_per_sess[cps_per_sess == 1].index)
    sessions_multi_cp = set(cps_per_sess[cps_per_sess > 1].index)
    print(f"sessions with 1 cp: {len(sessions_one_cp):,}")
    print(f"sessions with >1 cp: {len(sessions_multi_cp):,}")

    sess_meta = sessions[["session_id", "prompt_count", "duration_seconds", "user_persona",
                          "session_success", "agent_percentage", "tool_call_count",
                          "turn_count", "branch", "repo_id", "user_id"]].rename(
        columns={"branch": "session_branch", "user_id": "session_user_id"}
    )
    sess_meta_dict = sess_meta.set_index("session_id").to_dict("index")
    logs_dict = dict(zip(logs["session_id"], logs["context_md"]))

    print("loading conversations...")
    relevant_sessions = sessions_one_cp | sessions_multi_cp
    conv = pd.read_parquet(DATA / "conversations/train.parquet", columns=CONV_COLS)
    conv = conv[conv["session_id"].isin(relevant_sessions)]
    print(f"conversation rows: {len(conv):,}")

    # Pre-fill timestamps
    conv["timestamp"] = pd.to_datetime(conv["timestamp"], utc=True, errors="coerce")
    sess_to_conv = {}
    for sid, sub in conv.groupby("session_id"):
        sub = sub.sort_values("turn_number").copy()
        sub["timestamp"] = sub["timestamp"].ffill().bfill()
        sess_to_conv[sid] = sub

    print("building chunks...")
    chunks = []
    skipped = {"no_conv": 0, "no_prompts": 0, "empty_window": 0, "no_commit": 0}

    # === Branch 1: single-cp sessions ===
    print(f"  branch 1: {len(sessions_one_cp):,} single-cp sessions")
    one_cp_commits = valid_commits[valid_commits["session_id"].isin(sessions_one_cp)]
    for sid, sess_commits in one_cp_commits.groupby("session_id"):
        conv_df = sess_to_conv.get(sid)
        if conv_df is None or conv_df.empty:
            skipped["no_conv"] += 1
            continue
        useful = conv_df[conv_df["turn_type"].isin(KEEP_TYPES)]
        if useful.empty:
            skipped["no_conv"] += 1
            continue

        prompts = extract_prompts_from_context_md(logs_dict.get(sid, "") or "")
        if not prompts:
            ups = conv_df[conv_df["turn_type"] == "user_prompt"].sort_values("turn_number")
            for _, r in ups.iterrows():
                c = clean_prompt(r["content"])
                if c:
                    prompts.append(c)
        if not prompts:
            skipped["no_prompts"] += 1
            continue

        sess_meta_row = sess_meta_dict.get(sid, {})
        repo_id = sess_meta_row.get("repo_id")
        n_prompt_raw = (conv_df["turn_type"] == "user_prompt").sum()

        traj, edited_files, edit_count = build_traj_record(useful)
        sess_commits_sorted = sess_commits.sort_values("author_date")
        patches = [c["patch"] for _, c in sess_commits_sorted.iterrows() if isinstance(c["patch"], str)]
        shas = sess_commits_sorted["commit_sha"].tolist()
        msgs = sess_commits_sorted["commit_message"].tolist()
        commit_files = set()
        for fs in sess_commits_sorted["files_set"]:
            commit_files |= fs
        overlap = file_overlap_ratio(edited_files, commit_files)
        final_patch = "\n\n".join(patches)
        total_add = int(sess_commits_sorted["total_additions"].sum())
        total_del = int(sess_commits_sorted["total_deletions"].sum())

        quality = score_chunk(prompts, len(final_patch), len(traj),
                              len(commit_files), int(n_prompt_raw),
                              edit_tool_count=edit_count, files_overlap_ratio=overlap)

        chunks.append({
            "chunk_id": f"U1:{sid}",
            "strategy": "unified_single_cp",
            "session_id": sid,
            "checkpoint_pk": sess_commits_sorted.iloc[0]["checkpoint_pk"],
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
            "edit_tool_count": edit_count,
            "edited_files": sorted(edited_files),
            "commit_files": sorted(commit_files),
            "files_overlap_ratio": round(overlap, 3),
            "final_patch": final_patch,
            "patch_len_chars": len(final_patch),
            "patch_additions": total_add,
            "patch_deletions": total_del,
            "files_changed_count": len(commit_files),
            "commit_shas": shas,
            "commit_messages": msgs,
            "branch": sess_meta_row.get("session_branch") or "",
            "workspace_repo_url": repos_dict.get(repo_id),
            "workspace_base_sha_hint": f"{shas[0]}^" if shas else None,
            "workspace_first_commit_sha": shas[0] if shas else None,
            "workspace_last_commit_sha": shas[-1] if shas else None,
            "quality_score": quality["score"],
            "quality_label": quality["label"],
            "quality_reasons": quality["reasons"],
            "n_task_starts": quality["n_task_starts"],
        })

    # === Branch 2: multi-cp sessions, slice per commit by timestamp ===
    print(f"  branch 2: {len(sessions_multi_cp):,} multi-cp sessions")
    multi_cp_commits = valid_commits[valid_commits["session_id"].isin(sessions_multi_cp)]
    for sid, sess_commits in multi_cp_commits.groupby("session_id"):
        conv_df = sess_to_conv.get(sid)
        if conv_df is None or conv_df.empty:
            skipped["no_conv"] += 1
            continue
        useful = conv_df[conv_df["turn_type"].isin(KEEP_TYPES)]
        if useful.empty:
            skipped["no_conv"] += 1
            continue

        sess_meta_row = sess_meta_dict.get(sid, {})
        repo_id = sess_meta_row.get("repo_id")

        sess_commits = sess_commits.sort_values("author_date").reset_index(drop=True)
        prev_time = pd.Timestamp("1970-01-01", tz="UTC")

        for cidx, commit_row in sess_commits.iterrows():
            cur_time = commit_row["author_date"]
            window = useful[(useful["timestamp"] > prev_time) & (useful["timestamp"] <= cur_time)]
            if window.empty:
                skipped["empty_window"] += 1
                prev_time = cur_time
                continue

            # Prompts in window
            ups = window[window["turn_type"] == "user_prompt"].sort_values("turn_number")
            prompts = []
            for _, r in ups.iterrows():
                c = clean_prompt(r["content"])
                if c:
                    prompts.append(c)
            if not prompts:
                skipped["no_prompts"] += 1
                prev_time = cur_time
                continue

            n_prompt_raw = len(ups)
            traj, edited_files, edit_count = build_traj_record(window)
            commit_files = commit_row["files_set"]
            overlap = file_overlap_ratio(edited_files, commit_files)
            patch = commit_row["patch"] or ""

            quality = score_chunk(prompts, len(patch), len(traj),
                                  int(commit_row.get("files_changed_count") or 0),
                                  n_prompt_raw,
                                  edit_tool_count=edit_count,
                                  files_overlap_ratio=overlap)

            chunks.append({
                "chunk_id": f"U2:{commit_row['commit_sha']}",
                "strategy": "unified_multi_cp",
                "session_id": sid,
                "checkpoint_pk": commit_row["checkpoint_pk"],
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
                "edit_tool_count": edit_count,
                "edited_files": sorted(edited_files),
                "commit_files": sorted(commit_files),
                "files_overlap_ratio": round(overlap, 3),
                "final_patch": patch,
                "patch_len_chars": len(patch),
                "patch_additions": int(commit_row.get("total_additions") or 0),
                "patch_deletions": int(commit_row.get("total_deletions") or 0),
                "files_changed_count": int(commit_row.get("files_changed_count") or 0),
                "commit_shas": [commit_row["commit_sha"]],
                "commit_messages": [commit_row["commit_message"] or ""],
                "branch": sess_meta_row.get("session_branch") or "",
                "workspace_repo_url": repos_dict.get(repo_id),
                "workspace_base_sha_hint": f"{commit_row['commit_sha']}^",
                "workspace_first_commit_sha": commit_row["commit_sha"],
                "workspace_last_commit_sha": commit_row["commit_sha"],
                "quality_score": quality["score"],
                "quality_label": quality["label"],
                "quality_reasons": quality["reasons"],
                "n_task_starts": quality["n_task_starts"],
            })
            prev_time = cur_time

    print(f"\nbuilt {len(chunks):,} chunks")
    print(f"skipped: {skipped}")

    df_out = pd.DataFrame(chunks)
    df_out.to_parquet(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n=== unified summary ===")
    print(f"total chunks:    {len(df_out):,}")
    print(f"unique sessions: {df_out['session_id'].nunique():,}")
    print(f"\nstrategy split:")
    print(df_out["strategy"].value_counts().to_string())
    print(f"\nquality_label distribution:")
    print(df_out["quality_label"].value_counts().to_string())
    print(f"\nquality_score distribution:")
    print(df_out["quality_score"].describe(percentiles=[.1,.25,.5,.75,.9,.95]).round(3).to_string())
    print(f"\nfiles_overlap_ratio distribution:")
    print(df_out["files_overlap_ratio"].describe(percentiles=[.1,.25,.5,.75,.9]).round(3).to_string())
    print(f"\n--- GOLD chunks (score >= 0.9) ---")
    gold = df_out[df_out["quality_label"] == "gold"]
    print(f"count: {len(gold):,} ({len(gold)/len(df_out):.1%})")
    print(f"\n--- GOOD+ (score >= 0.75) ---")
    goodp = df_out[df_out["quality_score"] >= 0.75]
    print(f"count: {len(goodp):,} ({len(goodp)/len(df_out):.1%})")


if __name__ == "__main__":
    main()

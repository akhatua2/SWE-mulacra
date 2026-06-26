"""Strategy C: within-session sub-chunks by substantial-prompt boundaries.

For each single-session committed checkpoint, walk the conversation:
- Each substantial user prompt starts a candidate sub-chunk
- Sub-chunk ends at the next substantial prompt or session end
- Map each sub-chunk to commits whose files overlap with the sub-chunk's tool edits

Output: chunks where the prompt-to-patch mapping is intent-aware, not timestamp-aware.
"""
import json
import re
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_lib import (clean_prompt, extract_prompts_from_context_md,
                       is_substantial, score_chunk)

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "chunks_strategy_c.parquet"

CONV_COLS = ["session_id", "turn_number", "role", "turn_type", "content",
             "tool_name", "tool_input_json", "file_path", "timestamp"]

KEEP_TYPES = {"user_prompt", "assistant_response", "assistant_thinking",
              "tool_use", "tool_result", "summary"}

# Tools that actually modify files
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "Update", "Patch"}


def extract_file_path_from_tool_use(row) -> str | None:
    """Get the target file path from a tool_use row's JSON input."""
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


def main() -> None:
    print("loading...")
    sessions = pd.read_parquet(DATA / "sessions/train.parquet")
    checkpoints = pd.read_parquet(DATA / "checkpoints/train.parquet",
                                  columns=["checkpoint_pk", "commit_count", "session_count", "session_pks"])
    logs = pd.read_parquet(DATA / "session_logs/train.parquet", columns=["session_id", "context_md"])
    commits = pd.read_parquet(
        DATA / "commits/train.parquet",
        columns=["commit_sha", "checkpoint_pk", "commit_index", "commit_message", "patch",
                 "files_changed", "files_changed_count", "total_additions", "total_deletions",
                 "status", "author_date", "branch", "numstat"],
    )
    repos = pd.read_parquet(DATA / "repositories/train.parquet", columns=["repo_id", "url"])
    repos_dict = dict(zip(repos["repo_id"], repos["url"]))

    cp_single = checkpoints[(checkpoints["session_count"] == 1) & (checkpoints["commit_count"] >= 1)].copy()
    cp_single["session_id"] = cp_single["session_pks"].apply(
        lambda s: json.loads(s)[0] if isinstance(s, str) and s else None
    )

    valid_commits = commits[
        (commits["status"] == "ok")
        & (commits["checkpoint_pk"].isin(set(cp_single["checkpoint_pk"])))
    ].copy()
    valid_commits["session_id"] = valid_commits["checkpoint_pk"].map(
        dict(zip(cp_single["checkpoint_pk"], cp_single["session_id"]))
    )

    # Parse files_changed for each commit (format: "M\tpath\nA\tpath\n...")
    def parse_files(text):
        if not isinstance(text, str):
            return set()
        files = set()
        for line in text.strip().split("\n"):
            parts = line.split("\t")
            if len(parts) >= 2:
                files.add(parts[-1])
        return files
    valid_commits["files_set"] = valid_commits["files_changed"].apply(parse_files)
    print(f"valid commits: {len(valid_commits):,}")

    sess_meta = sessions[["session_id", "prompt_count", "duration_seconds", "user_persona",
                          "session_success", "agent_percentage", "tool_call_count",
                          "turn_count", "branch", "repo_id", "user_id"]].rename(
        columns={"branch": "session_branch", "user_id": "session_user_id"}
    )
    sess_meta_dict = sess_meta.set_index("session_id").to_dict("index")

    logs_dict = dict(zip(logs["session_id"], logs["context_md"]))

    print("loading conversations for relevant sessions...")
    sessions_with_commits = set(valid_commits["session_id"])
    conv = pd.read_parquet(DATA / "conversations/train.parquet", columns=CONV_COLS,
                           filters=[("session_id", "in", list(sessions_with_commits)[:5000])])
    print(f"conversation rows: {len(conv):,}")

    sess_to_conv = {sid: sub.sort_values("turn_number") for sid, sub in conv.groupby("session_id")}

    print("building sub-chunks...")
    chunks = []
    skipped = {"no_substantial": 0, "no_edits": 0, "no_commit_match": 0, "no_prompts": 0}

    grouped_commits = valid_commits.groupby("session_id")

    for sid, sess_commits in grouped_commits:
        conv_df = sess_to_conv.get(sid)
        if conv_df is None:
            continue

        sess_meta_row = sess_meta_dict.get(sid, {})
        repo_id = sess_meta_row.get("repo_id")

        # Get user_prompt rows ordered by turn_number
        ups = conv_df[conv_df["turn_type"] == "user_prompt"].sort_values("turn_number")
        cleaned = []
        for _, r in ups.iterrows():
            c = clean_prompt(r["content"])
            if c:
                cleaned.append({"turn_number": int(r["turn_number"]),
                                "text": c, "is_substantial": is_substantial(c)})
        if not cleaned:
            skipped["no_prompts"] += 1
            continue

        # Find substantial-prompt boundaries
        sub_indices = [i for i, p in enumerate(cleaned) if p["is_substantial"]]
        if not sub_indices:
            # No substantial prompt; fall back to first cleaned prompt
            sub_indices = [0]

        # Each substantial prompt anchors a sub-chunk
        # Sub-chunk i spans turns from cleaned[sub_indices[i]].turn_number to
        # cleaned[sub_indices[i+1]].turn_number - 1 (or session end)
        for i, anchor_idx in enumerate(sub_indices):
            start_turn = cleaned[anchor_idx]["turn_number"]
            if i + 1 < len(sub_indices):
                end_turn = cleaned[sub_indices[i + 1]]["turn_number"] - 1
            else:
                end_turn = int(conv_df["turn_number"].max())

            sub_conv = conv_df[(conv_df["turn_number"] >= start_turn) &
                               (conv_df["turn_number"] <= end_turn)]
            if sub_conv.empty:
                continue

            # All prompts in this sub-chunk's window
            sub_prompts = [p["text"] for p in cleaned
                          if start_turn <= p["turn_number"] <= end_turn]

            # Files edited in this sub-chunk via tool_use rows
            sub_edits = sub_conv[(sub_conv["turn_type"] == "tool_use") &
                                 (sub_conv["tool_name"].isin(EDIT_TOOLS))]
            edited_files = set()
            for _, r in sub_edits.iterrows():
                p = extract_file_path_from_tool_use(r)
                if p:
                    # normalize: use just the relative tail
                    edited_files.add(p)

            # Match commits whose files_set overlaps with our edited_files
            # (compare basenames OR suffix-of-path because tool paths are absolute and commit paths are relative)
            def match_commit(commit_files: set, edited: set) -> float:
                if not commit_files or not edited:
                    return 0.0
                # Build set of basenames from edited
                edit_basenames = set(p.split("/")[-1] for p in edited)
                commit_basenames = set(p.split("/")[-1] for p in commit_files)
                # Use suffix match: a commit file is matched if any edited path ends with it
                matched = 0
                for cf in commit_files:
                    cf_norm = cf.lstrip("./")
                    for ep in edited:
                        ep_norm = ep.replace("\\", "/")
                        if ep_norm.endswith("/" + cf_norm) or ep_norm == cf_norm:
                            matched += 1
                            break
                    else:
                        # fallback to basename
                        if cf.split("/")[-1] in edit_basenames:
                            matched += 1
                return matched / max(len(commit_files), 1)

            matched_commits = []
            for _, c in sess_commits.iterrows():
                overlap = match_commit(c["files_set"], edited_files)
                if overlap >= 0.3:
                    matched_commits.append((c, overlap))

            if not matched_commits:
                # If we have only 1 commit in the session, just assign it
                if len(sess_commits) == 1:
                    matched_commits = [(sess_commits.iloc[0], 1.0)]
                else:
                    skipped["no_commit_match"] += 1
                    continue

            # Sort commits by author_date (chronological)
            matched_commits.sort(key=lambda x: x[0]["author_date"])

            # Aggregate patches
            patches = [c["patch"] for c, _ in matched_commits if isinstance(c["patch"], str)]
            shas = [c["commit_sha"] for c, _ in matched_commits]
            msgs = [c["commit_message"] for c, _ in matched_commits]
            total_add = sum(int(c.get("total_additions") or 0) for c, _ in matched_commits)
            total_del = sum(int(c.get("total_deletions") or 0) for c, _ in matched_commits)
            files_count = sum(int(c.get("files_changed_count") or 0) for c, _ in matched_commits)

            # Trajectory
            sub_useful = sub_conv[sub_conv["turn_type"].isin(KEEP_TYPES)]
            traj = [{
                "turn_number": int(r["turn_number"]),
                "role": r.get("role") if isinstance(r.get("role"), str) else None,
                "turn_type": r["turn_type"],
                "content": r.get("content") if isinstance(r.get("content"), str) else "",
                "tool_name": r.get("tool_name") if isinstance(r.get("tool_name"), str) else None,
                "file_path": r.get("file_path") if isinstance(r.get("file_path"), str) else None,
                "timestamp": str(r["timestamp"]) if pd.notna(r["timestamp"]) else None,
            } for _, r in sub_useful.iterrows()]

            final_patch = "\n\n".join(patches)
            quality = score_chunk(sub_prompts, len(final_patch), len(traj),
                                  files_count, len(sub_prompts))

            chunks.append({
                "chunk_id": f"C:{sid}:{i}",
                "strategy": "C_prompt_bounded",
                "session_id": sid,
                "sub_chunk_index": i,
                "n_sub_chunks_in_session": len(sub_indices),
                "checkpoint_pk": ";".join(set(c["checkpoint_pk"] for c, _ in matched_commits)),
                "repo_id": repo_id,
                "repo_url": repos_dict.get(repo_id),
                "user_id": sess_meta_row.get("session_user_id"),
                "user_persona": sess_meta_row.get("user_persona"),
                "session_success": sess_meta_row.get("session_success"),
                "anchor_turn_number": start_turn,
                "end_turn_number": end_turn,
                "starting_prompt": sub_prompts[0],
                "all_user_prompts": sub_prompts,
                "n_user_prompts": len(sub_prompts),
                "trajectory": traj,
                "trajectory_len": len(traj),
                "edited_files_in_window": sorted(edited_files),
                "final_patch": final_patch,
                "patch_len_chars": len(final_patch),
                "patch_additions": total_add,
                "patch_deletions": total_del,
                "files_changed_count": files_count,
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
            })

    print(f"built {len(chunks):,} chunks")
    print(f"skipped: {skipped}")

    df_out = pd.DataFrame(chunks)
    df_out.to_parquet(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n=== strategy C chunk summary ===")
    print(f"chunks:             {len(df_out):,}")
    print(f"unique sessions:    {df_out['session_id'].nunique():,}")
    print(f"\nquality_label distribution:")
    print(df_out["quality_label"].value_counts().to_string())
    print(f"\nn_user_prompts per chunk distribution:")
    print(df_out["n_user_prompts"].describe(percentiles=[.5,.75,.9]).round(1).to_string())
    print(f"\npatch_len_chars distribution:")
    print(df_out["patch_len_chars"].describe(percentiles=[.5,.75,.9,.95]).round(0).to_string())


if __name__ == "__main__":
    main()

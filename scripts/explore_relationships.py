"""Map cardinalities across sessions/checkpoints/commits/conversations."""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"


def main() -> None:
    print("loading...")
    sessions = pd.read_parquet(DATA / "sessions/train.parquet")
    checkpoints = pd.read_parquet(DATA / "checkpoints/train.parquet")
    commits = pd.read_parquet(DATA / "commits/train.parquet",
                              columns=["commit_sha","checkpoint_pk","is_agent_author","files_changed_count","total_additions","total_deletions","status"])
    print(f"sessions:    {len(sessions):,}")
    print(f"checkpoints: {len(checkpoints):,}")
    print(f"commits:     {len(commits):,}")

    # --- checkpoints with commits ---
    cp_with_commits = checkpoints[checkpoints["commit_count"] >= 1]
    print(f"\ncheckpoints with >=1 commit: {len(cp_with_commits):,} ({len(cp_with_commits)/len(checkpoints):.1%})")

    # --- checkpoint linked to N sessions ---
    print("\ncheckpoint→session cardinality (filtered to commit_count>=1):")
    print(cp_with_commits["session_count"].value_counts().sort_index().head(8).to_string())

    # --- commits with status=ok and is_agent_author ---
    print(f"\ncommit status: {commits['status'].value_counts(dropna=False).to_dict()}")
    print(f"is_agent_author: {commits['is_agent_author'].value_counts().to_dict()}")

    # --- session prompt_count distribution ---
    print("\nsession.prompt_count distribution:")
    print(sessions["prompt_count"].describe(percentiles=[.5,.75,.9,.95]).round(1).to_string())
    print(f"sessions with prompt_count = 1: {(sessions['prompt_count']==1).sum():,}")
    print(f"sessions with prompt_count = 0: {(sessions['prompt_count']==0).sum():,}")

    # --- map: how many checkpoints per session? (via exploding session_pks) ---
    cp_explode = checkpoints[["checkpoint_pk","commit_count","session_pks","session_count"]].copy()
    cp_explode["session_pks_list"] = cp_explode["session_pks"].apply(
        lambda x: json.loads(x) if isinstance(x, str) and x else []
    )
    cp_explode = cp_explode.explode("session_pks_list").rename(columns={"session_pks_list": "session_id"})
    cp_explode = cp_explode[cp_explode["session_id"].notna()]
    print(f"\ntotal (checkpoint,session) edges: {len(cp_explode):,}")

    # checkpoints per session
    cps_per_session = cp_explode.groupby("session_id").size()
    print("\ncheckpoints per session (over all sessions linked to >=1 cp):")
    print(cps_per_session.describe(percentiles=[.5,.75,.9,.95,.99]).round(1).to_string())

    sessions_with_cp = set(cps_per_session.index)
    all_sessions = set(sessions["session_id"])
    print(f"\nsessions linked to >=1 checkpoint: {len(sessions_with_cp & all_sessions):,} / {len(all_sessions):,}")
    print(f"sessions with NO checkpoint:        {len(all_sessions - sessions_with_cp):,}")

    # checkpoints with commits per session
    cp_commits_explode = cp_explode[cp_explode["commit_count"] >= 1]
    cps_with_commit_per_session = cp_commits_explode.groupby("session_id").size()
    print(f"\nsessions linked to >=1 checkpoint with commits: {len(cps_with_commit_per_session):,}")
    print("checkpoints-with-commits per session distribution:")
    print(cps_with_commit_per_session.describe(percentiles=[.5,.75,.9,.95]).round(1).to_string())

    # --- joint distribution: prompts per session × checkpoints per session ---
    sess_simple = sessions[["session_id","prompt_count","files_touched_count","duration_seconds","user_persona","session_success"]].copy()
    sess_simple = sess_simple.merge(
        cps_per_session.rename("cps_total").reset_index(),
        on="session_id", how="left"
    ).fillna({"cps_total": 0})
    sess_simple = sess_simple.merge(
        cps_with_commit_per_session.rename("cps_with_commit").reset_index(),
        on="session_id", how="left"
    ).fillna({"cps_with_commit": 0})
    sess_simple["cps_total"] = sess_simple["cps_total"].astype(int)
    sess_simple["cps_with_commit"] = sess_simple["cps_with_commit"].astype(int)

    print("\n=== joint: prompts_per_session × cps_with_commits ===")
    print("(rows=prompt buckets, cols=#chkpts-with-commits)")
    sess_simple["prompt_bucket"] = pd.cut(
        sess_simple["prompt_count"],
        bins=[-1,0,1,2,3,5,10,20,1000],
        labels=["0","1","2","3","4-5","6-10","11-20","20+"],
    )
    sess_simple["cp_bucket"] = pd.cut(
        sess_simple["cps_with_commit"],
        bins=[-1,0,1,2,3,5,1000],
        labels=["0","1","2","3","4-5","6+"],
    )
    crosstab = pd.crosstab(sess_simple["prompt_bucket"], sess_simple["cp_bucket"])
    print(crosstab.to_string())

    # Promising buckets: 1-3 prompts AND 1 cp_with_commit -> classic atomic
    classic_atomic = sess_simple[
        (sess_simple["prompt_count"].between(1, 3))
        & (sess_simple["cps_with_commit"] == 1)
    ]
    print(f"\n[Strategy A candidates] 1-3 prompts + exactly 1 cp_with_commit: {len(classic_atomic):,} sessions")

    # multi-prompt sessions with multi-checkpoints (need Strategy C)
    multi = sess_simple[
        (sess_simple["prompt_count"] >= 4)
        & (sess_simple["cps_with_commit"] >= 2)
    ]
    print(f"[Strategy C candidates] 4+ prompts AND 2+ cps_with_commits: {len(multi):,} sessions")

    # commits per checkpoint (filtered)
    print(f"\ncommits per checkpoint (commit_count>=1 checkpoints only):")
    print(cp_with_commits["commit_count"].describe(percentiles=[.5,.75,.9,.95]).round(1).to_string())

    # save for downstream
    sess_simple.to_parquet(DATA / "session_chunk_summary.parquet")
    print(f"\nwrote {DATA}/session_chunk_summary.parquet")


if __name__ == "__main__":
    main()

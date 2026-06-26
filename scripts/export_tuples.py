"""Produce the final (prompt, trajectory, final_patch, workspace) tuples.

Reads chunks_unified.parquet and emits:
  - data/swe-chat/tuples_gold.parquet  (eval/test set, manual-precision ~77%)
  - data/swe-chat/tuples_good.parquet  (training set, broader coverage)
  - data/swe-chat/tuples_all.parquet   (everything score>=0.5)

Also dumps a small JSONL with workspace info for easy replay setup.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
SRC = DATA / "chunks_unified.parquet"


def project(df: pd.DataFrame) -> pd.DataFrame:
    """Project chunks to the final tuple schema."""
    out = pd.DataFrame()
    out["chunk_id"] = df["chunk_id"]
    # the input to the simulator
    out["task_prompt"] = df["starting_prompt"]
    out["all_user_prompts"] = df["all_user_prompts"]  # for ground-truth simulator scoring
    # the agent's trajectory (full conversation slice)
    out["trajectory"] = df["trajectory"]
    out["trajectory_len"] = df["trajectory_len"]
    # the final patch the simulator+agent should reproduce
    out["final_patch"] = df["final_patch"]
    out["patch_len_chars"] = df["patch_len_chars"]
    out["patch_additions"] = df["patch_additions"]
    out["patch_deletions"] = df["patch_deletions"]
    out["files_changed_count"] = df["files_changed_count"]
    out["commit_files"] = df["commit_files"]
    out["commit_shas"] = df["commit_shas"]
    out["commit_messages"] = df["commit_messages"]
    # workspace: what to clone and check out as base state
    out["workspace_repo_url"] = df["workspace_repo_url"]
    out["workspace_base_sha"] = df["workspace_base_sha_hint"]  # `{first_commit}^`
    out["workspace_first_commit_sha"] = df["workspace_first_commit_sha"]
    out["workspace_last_commit_sha"] = df["workspace_last_commit_sha"]
    out["branch"] = df["branch"]
    # provenance + quality
    out["session_id"] = df["session_id"]
    out["repo_id"] = df["repo_id"]
    out["user_id"] = df["user_id"]
    out["user_persona"] = df["user_persona"]
    out["session_success"] = df["session_success"]
    out["quality_score"] = df["quality_score"]
    out["quality_label"] = df["quality_label"]
    out["quality_reasons"] = df["quality_reasons"]
    out["files_overlap_ratio"] = df["files_overlap_ratio"]
    out["n_user_prompts"] = df["n_user_prompts"]
    out["n_task_starts"] = df["n_task_starts"]
    return out


def main() -> None:
    print(f"loading {SRC}...")
    df = pd.read_parquet(SRC)
    print(f"input chunks: {len(df):,}")

    projected = project(df)

    # Tier splits
    gold = projected[df["quality_label"] == "gold"]
    good_plus = projected[df["quality_score"] >= 0.75]
    all_ok = projected[df["quality_score"] >= 0.5]

    for name, sub in [("gold", gold), ("good", good_plus), ("all", all_ok)]:
        path = DATA / f"tuples_{name}.parquet"
        sub.to_parquet(path)
        size_mb = path.stat().st_size / 1024 / 1024
        print(f"  wrote {path.name} ({len(sub):,} tuples, {size_mb:.1f} MB)")

    # Quick summary
    print()
    print("=" * 70)
    print("FINAL TUPLE COUNTS")
    print("=" * 70)
    print(f"  gold  (quality_label==gold, ~77% atomic):       {len(gold):,}")
    print(f"  good  (quality_score >= 0.75):                  {len(good_plus):,}")
    print(f"  all   (quality_score >= 0.5):                   {len(all_ok):,}")
    print()
    print("=== unique cardinalities (gold tier) ===")
    print(f"  unique sessions: {gold['session_id'].nunique():,}")
    print(f"  unique users:    {gold['user_id'].nunique():,}")
    print(f"  unique repos:    {gold['repo_id'].nunique():,}")
    print()
    print("=== persona breakdown (gold) ===")
    print(gold["user_persona"].value_counts(dropna=False).to_string())
    print()
    print("=== patch size (gold) ===")
    print(gold["patch_len_chars"].describe(percentiles=[.5,.75,.9,.95]).round(0).to_string())
    print()
    print("=== trajectory size (gold) ===")
    print(gold["trajectory_len"].describe(percentiles=[.5,.75,.9,.95]).round(0).to_string())


if __name__ == "__main__":
    main()

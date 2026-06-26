"""Render chunks as human-readable text so we can spot-check atomicity."""
import argparse
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"


def render_chunk(row: pd.Series, max_traj: int = 8, max_patch_chars: int = 1500,
                 max_prompt_chars: int = 800) -> str:
    out = []
    out.append("=" * 90)
    qscore = row.get("quality_score", "?")
    qlabel = row.get("quality_label", "?")
    overlap = row.get("files_overlap_ratio", "?")
    qreasons = row.get("quality_reasons", "?")
    if hasattr(qreasons, "tolist"):
        qreasons = qreasons.tolist()
    out.append(f"CHUNK_ID:   {row['chunk_id']}  score={qscore} ({qlabel})  overlap={overlap}")
    out.append(f"reasons:    {qreasons}")
    out.append(f"strategy:   {row['strategy']}")
    out.append(f"session:    {row['session_id']}")
    out.append(f"repo:       {row['repo_id']}  (url: {row.get('repo_url')})")
    out.append(f"user:       {row.get('user_id')}  persona: {row.get('user_persona')}")
    out.append(f"workspace:  {row['workspace_repo_url']} @ {row.get('workspace_base_sha_hint', '?')}")
    cs = row.get('commit_shas') if 'commit_shas' in row.index else None
    if cs is None or (hasattr(cs, '__len__') and len(cs) == 0):
        cs = [row.get('commit_sha')]
    elif hasattr(cs, 'tolist'):
        cs = cs.tolist()
    out.append(f"commits:    {cs}")
    if "commit_message" in row.index and isinstance(row["commit_message"], str):
        msg = row["commit_message"].strip().split("\n")[0]
        out.append(f"commit_msg: {msg[:120]}")
    out.append(f"size:       {row['n_user_prompts']} prompts | {row['trajectory_len']} turns | "
               f"{row['patch_len_chars']:,} patch chars | +{row.get('patch_additions',0)}/-{row.get('patch_deletions',0)} lines")
    out.append("")

    prompts = row["all_user_prompts"]
    if hasattr(prompts, "tolist"):
        prompts = prompts.tolist()
    out.append(f"--- USER PROMPTS ({len(prompts)}) ---")
    for i, p in enumerate(prompts[:5], 1):
        snippet = p[:max_prompt_chars].replace("\n", " ")
        suffix = "..." if len(p) > max_prompt_chars else ""
        out.append(f"  [{i}] ({len(p.split())}w) {snippet}{suffix}")
    if len(prompts) > 5:
        out.append(f"  ... and {len(prompts)-5} more prompts")
    out.append("")

    # Trajectory: just show roles + tool names, with first/last few full turns
    traj = row["trajectory"]
    if hasattr(traj, "tolist"):
        traj = traj.tolist()
    out.append(f"--- TRAJECTORY ({len(traj)} turns) ---")
    if len(traj) <= max_traj:
        show = traj
    else:
        show = traj[:max_traj//2] + [{"_marker": True}] + traj[-max_traj//2:]
    for t in show:
        if "_marker" in t:
            out.append(f"   ... ({len(traj) - max_traj} turns elided) ...")
            continue
        role = t.get("role", "?")
        tt = t.get("turn_type", "?")
        tool = t.get("tool_name") or ""
        fp = t.get("file_path") or ""
        head = (t.get("content") or "")[:200].replace("\n", " ")
        out.append(f"   [t{t.get('turn_number')} {role}/{tt} {tool} {fp}] {head}")
    out.append("")

    out.append("--- PATCH (truncated) ---")
    patch = row["final_patch"] or ""
    if len(patch) > max_patch_chars:
        out.append(patch[:max_patch_chars])
        out.append(f"... ({len(patch) - max_patch_chars} more chars elided)")
    else:
        out.append(patch)
    out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=["a", "b", "c", "unified", "all"], default="all")
    ap.add_argument("--quality", choices=["gold", "good+", "ok+", "all"], default="all")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--filter-patch-max", type=int, default=200_000,
                    help="Skip chunks with patches larger than this for readability")
    args = ap.parse_args()

    if args.strategy == "all":
        strategies = ["a", "b", "c"]
    elif args.strategy == "unified":
        strategies = ["unified"]
    else:
        strategies = [args.strategy]
    all_parts = []
    for s in strategies:
        if s == "unified":
            path = DATA / "chunks_unified.parquet"
        else:
            path = DATA / f"chunks_strategy_{s}.parquet"
        if not path.exists():
            print(f"missing: {path}")
            continue
        df = pd.read_parquet(path)
        before = len(df)
        df = df[df["patch_len_chars"] <= args.filter_patch_max]
        # quality filter
        if args.quality != "all" and "quality_label" in df.columns:
            if args.quality == "gold":
                df = df[df["quality_label"] == "gold"]
            elif args.quality == "good+":
                df = df[df["quality_score"] >= 0.75]
            elif args.quality == "ok+":
                df = df[df["quality_score"] >= 0.5]
        print(f"Strategy {s.upper()}: {len(df):,} chunks (dropped {before - len(df):,} filtered)")
        if len(df) == 0:
            continue
        sample = df.sample(min(args.n, len(df)), random_state=args.seed)
        all_parts.append(f"\n\n{'#' * 90}\n# STRATEGY {s.upper()} — {len(sample)} random chunks\n{'#' * 90}\n")
        for _, row in sample.iterrows():
            all_parts.append(render_chunk(row))
            all_parts.append("")

    text = "\n".join(all_parts)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text):,} chars)")
    else:
        print(text)


if __name__ == "__main__":
    main()

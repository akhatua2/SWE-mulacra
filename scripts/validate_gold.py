"""Render 30 gold chunks in a compact format for manual labeling, also auto-score on simple heuristics."""
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA.parent / "validate_gold.txt"

# Heuristic: extract first sentence from commit message (the "what")
def commit_subject(patch: str) -> str:
    if not isinstance(patch, str):
        return ""
    # Patches start with "commit SHA\nAuthor: ...\nDate: ...\n\n    Subject line"
    m = re.search(r"\n\n    ([^\n]+)", patch)
    return (m.group(1) if m else "").strip()


def main():
    df = pd.read_parquet(DATA / "chunks_unified.parquet")
    gold = df[df["quality_label"] == "gold"].copy()
    gold = gold[gold["patch_len_chars"] <= 100_000]
    print(f"gold pool (patch <= 100KB): {len(gold):,}")

    sample = gold.sample(30, random_state=99)
    lines = []
    lines.append("# 30 GOLD chunks for manual atomicity labeling\n")
    lines.append("# Format: prompt → patch subject\n")
    lines.append("# Label each as: GOOD (atomic, prompt→patch coherent) | MEH (partial fit) | BAD (mismatch / multi-task)\n\n")

    for i, (_, r) in enumerate(sample.iterrows(), 1):
        lines.append(f"\n{'='*100}")
        lines.append(f"#{i:>2}  {r['chunk_id']}  | score={r['quality_score']} | overlap={r['files_overlap_ratio']}")
        lines.append(f"     repo={r['repo_id']}  user={r['user_id']}  persona={r['user_persona']}")
        lines.append(f"     {r['n_user_prompts']} prompts | {r['trajectory_len']} turns | "
                     f"{r['patch_len_chars']:,} patch chars | "
                     f"+{r['patch_additions']}/-{r['patch_deletions']} lines | "
                     f"{r['files_changed_count']} files")
        lines.append("")
        lines.append("PROMPTS:")
        prompts = r["all_user_prompts"]
        if hasattr(prompts, "tolist"):
            prompts = prompts.tolist()
        for j, p in enumerate(prompts, 1):
            snippet = p[:300].replace("\n", " ")
            tail = "..." if len(p) > 300 else ""
            lines.append(f"  [{j}] ({len(p.split())}w) {snippet}{tail}")
        lines.append("")
        lines.append(f"COMMIT_SUBJECT: {commit_subject(r['final_patch'])}")
        lines.append(f"FILES_CHANGED:  {r['commit_files'][:8] if hasattr(r['commit_files'], '__len__') else r['commit_files']}")
        lines.append("")
        lines.append("LABEL: [ ]")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

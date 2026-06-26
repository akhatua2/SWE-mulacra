"""Render synthesized openers next to originals for manual quality review."""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OPENERS = DATA / "openers_gold.jsonl"
OUT = DATA / "review_openers.txt"


def main() -> None:
    df = pd.read_parquet(DATA / "chunks_unified.parquet")
    df_by_id = df.set_index("chunk_id")

    openers = []
    with OPENERS.open() as f:
        for line in f:
            openers.append(json.loads(line))

    lines = []
    for o in openers:
        cid = o["chunk_id"]
        if cid not in df_by_id.index:
            continue
        chunk = df_by_id.loc[cid]
        prompts = list(chunk["all_user_prompts"])
        commit_msg = ""
        cms = chunk.get("commit_messages")
        if cms is not None and len(cms) > 0:
            commit_msg = str(cms[0]).split("\n")[0]
        cf = chunk.get("commit_files")
        files = list(cf) if cf is not None and hasattr(cf, "__len__") and len(cf) > 0 else []

        lines.append("=" * 100)
        lines.append(f"CHUNK: {cid}")
        lines.append(f"repo:  {chunk['repo_id']}  user_persona: {chunk['user_persona']}")
        lines.append(f"commit: {commit_msg[:120]}")
        lines.append(f"files:  {files[:5]}")
        lines.append("")
        lines.append("--- ORIGINAL USER PROMPTS ---")
        for i, p in enumerate(prompts[:6], 1):
            snippet = p[:300].replace("\n", " ")
            lines.append(f"  [{i}] ({len(p.split())}w) {snippet}{'...' if len(p) > 300 else ''}")
        if len(prompts) > 6:
            lines.append(f"  ... +{len(prompts)-6} more")
        lines.append("")
        lines.append("--- SYNTHESIZED user_message ---")
        um = o.get("user_message") or "(none)"
        lines.append(um)
        lines.append("")
        lines.append("--- SYNTHESIZED hint ---")
        hint = o.get("hint") or "(none)"
        lines.append(hint)
        lines.append("")
        lines.append("QUALITY: [ ]  (style-match? initial-knowledge? captures intent? hint usable?)")
        lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

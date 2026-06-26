"""Render synthesized openers as readable Markdown."""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "dataset_preview.md"


def trim(s: str, n: int) -> str:
    if not isinstance(s, str):
        return ""
    return s if len(s) <= n else s[:n].rstrip() + "..."


def main() -> None:
    openers = [json.loads(l) for l in open(DATA / "openers_gold.jsonl")]
    chunks = pd.read_parquet(DATA / "chunks_unified.parquet").set_index("chunk_id")

    md = ["# Pilot dataset — synthesized openers + hints", "",
          f"**Total**: {len(openers)} gold chunks", "",
          "Each entry shows the original user prompts (cleaned, in order), "
          "the synthesized `user_message` (style-matched opener for the simulator), "
          "and the `hint` (SWE-bench style task for a standalone coding agent).", "",
          "---", ""]

    for i, o in enumerate(openers, 1):
        cid = o["chunk_id"]
        if cid not in chunks.index:
            continue
        c = chunks.loc[cid]
        files = list(c["commit_files"]) if hasattr(c["commit_files"], "__len__") else []
        msgs = list(c["commit_messages"]) if hasattr(c["commit_messages"], "__len__") else []
        commit_subj = (msgs[0].split("\n")[0] if msgs else "")
        prompts = list(c["all_user_prompts"])

        md.append(f"## {i}. `{cid}`")
        md.append("")
        md.append(f"- **Repo**: `{c['repo_id']}`")
        md.append(f"- **Persona**: {c['user_persona']}")
        md.append(f"- **Patch**: +{c['patch_additions']}/-{c['patch_deletions']} lines across "
                  f"{len(files)} file(s)")
        md.append(f"- **Commit**: *{commit_subj[:120]}*")
        if files:
            md.append(f"- **Files**: " + ", ".join(f"`{f}`" for f in files[:5]) +
                      (f" *(+{len(files)-5} more)*" if len(files) > 5 else ""))
        md.append("")

        md.append(f"**Original user prompts** ({len(prompts)} total):")
        for j, p in enumerate(prompts[:5], 1):
            snippet = trim(p, 250).replace("\n", " ")
            md.append(f"> {j}. *({len(p.split())}w)* {snippet}")
        if len(prompts) > 5:
            md.append(f"> ... *(+{len(prompts)-5} more prompts)*")
        md.append("")

        md.append("**Synthesized `user_message`** (what the simulator sends):")
        md.append("")
        md.append("```")
        md.append(o.get("user_message", "(none)").strip())
        md.append("```")
        md.append("")

        md.append("**Synthesized `hint`** (SWE-bench style spec):")
        md.append("")
        md.append("```")
        md.append(o.get("hint", "(none)").strip())
        md.append("```")
        md.append("")
        md.append("---")
        md.append("")

    OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

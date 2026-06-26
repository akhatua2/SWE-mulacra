"""CLI entry point: `swem-build-dataset`."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from swe_mulacra.dataset.builder import BuildConfig, build_eval_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="swem-build-dataset",
        description="Materialize the SWE-mulacra eval dataset.",
    )
    p.add_argument(
        "--chunks",
        type=Path,
        default=Path("data/swe-chat/chunks_unified.parquet"),
        help="Path to chunks_unified.parquet (default: %(default)s)",
    )
    p.add_argument(
        "--openers",
        type=Path,
        default=Path("data/swe-chat/openers_gold.jsonl"),
        help="Path to openers_gold.jsonl (default: %(default)s)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/swe-chat/eval_dataset"),
        help="Output directory for the eval dataset (default: %(default)s)",
    )
    p.add_argument(
        "--max-patch-chars",
        type=int,
        default=200_000,
        help="Skip tasks whose gold patch exceeds this size (default: %(default)s)",
    )
    p.add_argument(
        "--max-trajectory-turns",
        type=int,
        default=600,
        help="Skip tasks whose trajectory exceeds this turn count (default: %(default)s)",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip tasks that already have a Dockerfile on disk (idempotent rebuild).",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true", help="Verbose logging."
    )
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    config = BuildConfig(
        chunks_parquet=args.chunks,
        openers_jsonl=args.openers,
        output_dir=args.output,
        max_patch_chars=args.max_patch_chars,
        max_trajectory_turns=args.max_trajectory_turns,
        skip_existing=args.skip_existing,
    )
    result = build_eval_dataset(config)
    print(result.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

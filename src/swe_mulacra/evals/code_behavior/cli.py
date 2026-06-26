"""CLI entrypoints for the code-behavior eval.

Commands
--------
  swem-run-eval     Run conditions (ground_truth / without_user / with_user),
                    optionally K times, render screenshots, score vs ground truth.
  swem-build-persona  Pre-build a user persona from SWE-chat data.
  swem-analyze      Generate side-by-side comparisons + diff heatmaps from an
                    experiment output directory.

Typical workflow
----------------
  # 1. Pre-build persona (one-time per user)
  swem-build-persona --user-id cteyton

  # 2. Run the full 3-condition experiment, 3 runs of each agent condition
  swem-run-eval --task-id U1_04f9c6b0-e650-4aec-91c6-74cd2376fecc \\
                --output data/runs/exp2 --runs 3 --skip-docker-build

  # 3. Produce comparison images + summary
  swem-analyze --exp-dir data/runs/exp2 --output results/exp1
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
from pathlib import Path

logger = logging.getLogger("swe_mulacra.eval.cli")


# ─────────────────────────────────────────────────────────────────────────────
# swem-run-eval
# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="swem-run-eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--task-id", required=True,
                   help="Task ID, e.g. U1_04f9c6b0-e650-4aec-91c6-74cd2376fecc")
    p.add_argument("--output", type=Path, default=Path("data/runs/exp1"),
                   help="Root output directory (default: %(default)s)")
    p.add_argument("--tasks-dir", type=Path,
                   default=Path("data/swe-chat/eval_dataset/tasks"),
                   help="Root directory of eval tasks (default: %(default)s)")
    p.add_argument("--conditions", default="ground_truth,without_user,with_user",
                   help="Comma-separated conditions to run (default: %(default)s)")
    p.add_argument("--runs", type=int, default=1,
                   help="Number of independent runs per agent condition "
                        "(without_user / with_user). ground_truth always runs once. "
                        "(default: %(default)s)")
    p.add_argument("--agent-model", default="anthropic/claude-sonnet-4-6",
                   help="LiteLLM model for the coding agent (default: %(default)s)")
    p.add_argument("--user-model", default="claude-haiku-4-5-20251001",
                   help="Anthropic model for the user simulator (default: %(default)s)")
    p.add_argument("--personas-dir", type=Path, default=Path("data/personas"),
                   help="Directory with pre-built persona files (default: %(default)s)")
    p.add_argument("--parquet", type=Path,
                   default=Path("data/swe-chat/conversations/train.parquet"),
                   help="SWE-chat conversations parquet for persona building")
    p.add_argument("--skip-docker-build", action="store_true",
                   help="Assume Docker image already exists; skip docker build")
    p.add_argument("--skip-render", action="store_true",
                   help="Run agent conditions only; skip screenshot rendering")
    p.add_argument("--skip-score", action="store_true",
                   help="Skip SSIM scoring against ground truth")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    task_id = args.task_id
    task_dir = args.tasks_dir / task_id

    if not task_dir.exists():
        logger.error("Task directory not found: %s", task_dir)
        return 1

    ws = json.loads((task_dir / "workspace.json").read_text())
    repo_url: str = ws["repo_url"]
    base_sha: str = ws.get("base_sha_hint") or ws["first_commit_sha"]

    tasks_jsonl = args.tasks_dir.parent / "tasks.jsonl"
    user_id = "unknown"
    if tasks_jsonl.exists():
        for line in tasks_jsonl.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("task_id") == task_id:
                user_id = entry.get("user_id", "unknown")
                break

    from swe_mulacra.evals.code_behavior.render import render_condition
    from swe_mulacra.evals.code_behavior.score import compare_to_ground_truth

    # results[condition] = list of {run, patch_bytes, ssim, pixel_diff_pct}
    results: dict[str, list[dict]] = {}
    gt_png: Path | None = None

    # ── ground_truth ─────────────────────────────────────────────────────────
    if "ground_truth" in conditions:
        patch_path = task_dir / "final_patch.diff"
        patch = patch_path.read_text() if patch_path.exists() else ""
        run_dir = args.output / "ground_truth"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "submission.diff").write_text(patch)
        print(f"[ground_truth] patch: {len(patch)} bytes")

        if not args.skip_render:
            try:
                png = render_condition(
                    condition="ground_truth",
                    task_id=task_id,
                    patch=patch,
                    output_dir=args.output,
                    task_dir=task_dir,
                    repo_url=repo_url,
                    base_sha=base_sha,
                )
                gt_png = png
                print(f"[ground_truth] render → {png}")
            except Exception:
                logger.exception("[ground_truth] render failed")

    # ── agent conditions ──────────────────────────────────────────────────────
    agent_conditions = [c for c in conditions if c in ("without_user", "with_user")]

    if agent_conditions:
        from swe_mulacra.simulator.persona import build_persona, load_persona
        from swe_mulacra.simulator.base import NoOpUserSim, UserSim
        from swe_mulacra.evals.code_behavior.runner import run_condition

        persona: dict[str, str] = {}
        if "with_user" in agent_conditions:
            try:
                persona = load_persona(user_id, args.personas_dir)
                print(f"[with_user] loaded persona for {user_id}")
            except FileNotFoundError:
                print(f"[with_user] building persona for {user_id} ...")
                persona = build_persona(user_id, args.parquet,
                                        output_dir=args.personas_dir)

        for condition in agent_conditions:
            results[condition] = []
            n_runs = args.runs

            for run_i in range(1, n_runs + 1):
                # Directory layout: output/condition/ for single run,
                #                   output/condition/run_N/ for multi-run
                if n_runs == 1:
                    run_dir = args.output
                else:
                    run_dir = args.output / f"run_{run_i}"

                run_label = f"{condition} run {run_i}/{n_runs}"
                print(f"\n[{run_label}] starting ...")

                sim = NoOpUserSim() if condition == "without_user" else UserSim(
                    persona, model=args.user_model
                )

                patch = run_condition(
                    task_id=task_id,
                    task_dir=task_dir,
                    condition=condition,
                    output_dir=run_dir,
                    agent_model=args.agent_model,
                    user_sim=sim,
                    skip_docker_build=args.skip_docker_build,
                )

                entry: dict = {"run": run_i, "patch_bytes": len(patch or "")}
                if not patch:
                    print(f"[{run_label}] FAILED — no patch")
                    results[condition].append(entry)
                    continue

                print(f"[{run_label}] patch: {len(patch)} bytes, "
                      f"interjections: {sim.n_interjections}")

                # Render
                png: Path | None = None
                if not args.skip_render:
                    try:
                        png = render_condition(
                            condition=condition,
                            task_id=task_id,
                            patch=patch,
                            output_dir=run_dir,
                            task_dir=task_dir,
                            repo_url=repo_url,
                            base_sha=base_sha,
                        )
                        print(f"[{run_label}] render → {png}")
                    except Exception:
                        logger.exception("[%s] render failed", run_label)

                # Score vs ground truth
                if not args.skip_score and png and png.exists():
                    # Find ground truth render
                    gt = gt_png or (args.output / "ground_truth"
                                    / "render_ground_truth.png")
                    if gt.exists():
                        scores = compare_to_ground_truth(gt, png)
                        entry.update(scores)
                        print(f"[{run_label}] SSIM={scores['ssim']:.4f}  "
                              f"pixel_diff={scores['pixel_diff_pct']:.4f}")
                    else:
                        logger.warning("No ground truth render found at %s", gt)

                results[condition].append(entry)

    # ── Summary ───────────────────────────────────────────────────────────────
    if results:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for condition, runs in results.items():
            valid = [r for r in runs if "ssim" in r]
            if not valid:
                print(f"\n{condition}: no scored runs")
                continue
            ssims = [r["ssim"] for r in valid]
            pixels = [r["pixel_diff_pct"] for r in valid]
            mean_ssim = statistics.mean(ssims)
            std_ssim = statistics.stdev(ssims) if len(ssims) > 1 else 0.0
            print(f"\n{condition} (n={len(valid)}):")
            print(f"  SSIM:       {mean_ssim:.4f} ± {std_ssim:.4f}")
            print(f"  pixel_diff: {statistics.mean(pixels):.4f}")

        (args.output / "results.json").write_text(
            json.dumps({"task_id": task_id, "results": results}, indent=2)
        )
        print(f"\nResults saved → {args.output}/results.json")

    return 0


# ─────────────────────────────────────────────────────────────────────────────
# swem-build-persona
# ─────────────────────────────────────────────────────────────────────────────

def build_persona_cli(argv: list[str] | None = None) -> int:
    """swem-build-persona — distil a user persona from SWE-chat history."""
    p = argparse.ArgumentParser(prog="swem-build-persona")
    p.add_argument("--user-id", required=True)
    p.add_argument("--parquet", type=Path,
                   default=Path("data/swe-chat/conversations/train.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("data/personas"))
    p.add_argument("--max-samples", type=int, default=40)
    args = p.parse_args(argv)

    from dotenv import load_dotenv
    load_dotenv()
    from swe_mulacra.simulator.persona import build_persona
    files = build_persona(
        args.user_id, args.parquet,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
    )
    for fname in files:
        print(f"  wrote {args.output_dir / args.user_id / fname}")
    return 0


# ─────────────────────────────────────────────────────────────────────────────
# swem-analyze
# ─────────────────────────────────────────────────────────────────────────────

def analyze_cli(argv: list[str] | None = None) -> int:
    """swem-analyze — generate comparison images + SSIM table from an experiment dir.

    Reads render_<condition>.png files from an experiment output directory,
    computes SSIM vs ground truth, and saves:
      <output>/comparison_side_by_side.png
      <output>/<condition>_diff.png   (pixel-diff heatmap)
      <output>/scores.json
    """
    p = argparse.ArgumentParser(
        prog="swem-analyze",
        description=analyze_cli.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--exp-dir", type=Path, required=True,
                   help="Experiment output dir (contains ground_truth/, without_user/, ...)")
    p.add_argument("--output", type=Path, required=True,
                   help="Where to save comparison images and scores.json")
    p.add_argument("--runs", type=int, default=1,
                   help="Number of repeated runs to aggregate (default: %(default)s)")
    args = p.parse_args(argv)

    import shutil
    import numpy as np
    from PIL import Image, ImageDraw
    from swe_mulacra.evals.code_behavior.score import (
        compare_to_ground_truth, _load_gray,
    )

    args.output.mkdir(parents=True, exist_ok=True)

    gt_png = args.exp_dir / "ground_truth" / "render_ground_truth.png"
    if not gt_png.exists():
        logger.error("Ground truth render not found: %s", gt_png)
        return 1

    shutil.copy(gt_png, args.output / "ground_truth.png")

    conditions = ["without_user", "with_user"]
    all_scores: dict[str, list[dict]] = {}

    for condition in conditions:
        all_scores[condition] = []
        n_runs = args.runs

        for run_i in range(1, n_runs + 1):
            if n_runs == 1:
                cond_dir = args.exp_dir / condition
            else:
                cond_dir = args.exp_dir / f"run_{run_i}" / condition

            png_name = f"render_{condition}.png"
            png = cond_dir / png_name
            if not png.exists():
                logger.warning("Missing render: %s", png)
                continue

            scores = compare_to_ground_truth(gt_png, png)
            all_scores[condition].append({"run": run_i, "png": str(png), **scores})

        # Copy best render (highest SSIM) to output/
        if all_scores[condition]:
            best = max(all_scores[condition], key=lambda r: r["ssim"])
            best_src = Path(best["png"])
            dest = args.output / f"{condition}_best.png"
            shutil.copy(best_src, dest)
            print(f"{condition} best: SSIM={best['ssim']:.4f} → {dest.name}")

    # ── Side-by-side ─────────────────────────────────────────────────────────
    panel_files = [
        ("ground_truth.png", "A: Ground Truth (cteyton)"),
        ("without_user_best.png", "B: Without User"),
        ("with_user_best.png", "C: With User Simulator"),
    ]
    panels, panel_labels = [], []
    for fname, label in panel_files:
        fp = args.output / fname
        if fp.exists():
            panels.append(Image.open(fp).convert("RGB"))
            panel_labels.append(label)

    if len(panels) >= 2:
        target_h = max(img.height for img in panels)
        LABEL_H = 30
        resized = [
            img.resize((int(img.width * target_h / img.height), target_h), Image.LANCZOS)
            for img in panels
        ]
        GAP = 6
        total_w = sum(r.width for r in resized) + GAP * (len(resized) - 1)
        composite = Image.new("RGB", (total_w, target_h + LABEL_H), (18, 18, 18))
        draw = ImageDraw.Draw(composite)
        x = 0
        for img, label in zip(resized, panel_labels):
            composite.paste(img, (x, LABEL_H))
            draw.text((x + 6, 6), label, fill=(210, 210, 210))
            x += img.width + GAP
        out = args.output / "comparison_side_by_side.png"
        composite.save(out)
        print(f"Saved side-by-side comparison → {out.name}")

    # ── Pixel-diff heatmaps ───────────────────────────────────────────────────
    gt_gray = _load_gray(gt_png)
    h, w = gt_gray.shape
    for condition in conditions:
        best_file = args.output / f"{condition}_best.png"
        if not best_file.exists():
            continue
        cand = _load_gray(best_file, size=(w, h))
        diff = np.abs(gt_gray - cand)
        diff_vis = (diff * 4 * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(diff_vis).save(args.output / f"{condition}_diff.png")
        print(f"Saved diff heatmap → {condition}_diff.png")

    # ── Aggregate scores ──────────────────────────────────────────────────────
    summary: dict[str, dict] = {}
    print("\n=== SCORES ===")
    for condition, runs in all_scores.items():
        if not runs:
            continue
        ssims = [r["ssim"] for r in runs]
        pixels = [r["pixel_diff_pct"] for r in runs]
        summary[condition] = {
            "n": len(runs),
            "ssim_mean": round(statistics.mean(ssims), 4),
            "ssim_std": round(statistics.stdev(ssims) if len(ssims) > 1 else 0.0, 4),
            "pixel_diff_mean": round(statistics.mean(pixels), 4),
            "runs": runs,
        }
        print(f"  {condition}: SSIM {statistics.mean(ssims):.4f} ± "
              f"{(statistics.stdev(ssims) if len(ssims)>1 else 0.0):.4f}  "
              f"pixel_diff {statistics.mean(pixels):.4f}  (n={len(runs)})")

    (args.output / "scores.json").write_text(json.dumps(summary, indent=2))
    print(f"\nScores saved → {args.output}/scores.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

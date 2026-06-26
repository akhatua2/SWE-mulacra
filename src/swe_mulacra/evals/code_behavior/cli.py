"""CLI entrypoints for the code-behavior eval.

Commands
--------
  swem-run-eval     Run conditions (ground_truth / without_user / with_user),
                    optionally K times.  Scoring is delegated to a per-task
                    eval.py script — the harness is eval-type-agnostic.
  swem-build-persona  Pre-build a user persona from SWE-chat data.
  swem-analyze      Generate side-by-side comparisons + diff heatmaps
                    (screenshot tasks only).

Per-task eval scripts
---------------------
Every task directory MUST contain an eval.py (task setup is incomplete otherwise):

    eval.py --candidate submission.diff --ground-truth final_patch.diff
    → prints one line of JSON with score fields

The harness errors out if eval.py is missing.  Each task is also expected to
supply a Dockerfile and any seed fixtures needed to build the Docker image.

Typical workflow
----------------
  # 1. Pre-build persona (one-time per user)
  swem-build-persona --user-id Soph

  # 2. Run 3-condition experiment, 3 runs each
  swem-run-eval --task-id U1_170cebcc-4cb9-42aa-a322-6e590fc9db0d \\
                --output data/runs/exp2 --runs 3

  # Output is always at <output>/<task_id>/ so multiple tasks share one root.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger("swe_mulacra.eval.cli")


def _run_task_eval(task_dir: Path, candidate_diff: Path, gt_diff: Path) -> dict | None:
    """Call task_dir/eval.py and return the parsed JSON scores, or None on failure."""
    eval_script = task_dir / "eval.py"
    if not eval_script.exists():
        return None
    try:
        result = subprocess.run(
            [sys.executable, str(eval_script),
             "--candidate", str(candidate_diff),
             "--ground-truth", str(gt_diff)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout.strip())
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        logger.warning("eval.py failed: %s", exc)
        return None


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
                   help="Task ID, e.g. U1_170cebcc-4cb9-42aa-a322-6e590fc9db0d")
    p.add_argument("--output", type=Path, default=Path("data/runs/exp1"),
                   help="Root output directory (default: %(default)s)")
    p.add_argument("--tasks-dir", type=Path,
                   default=Path("data/swe-chat/eval_dataset/tasks"),
                   help="Root directory of eval tasks (default: %(default)s)")
    p.add_argument("--conditions", default="ground_truth,without_user,with_user",
                   help="Comma-separated conditions to run (default: %(default)s). "
                        "Available: ground_truth, without_user, with_user, via_sim. "
                        "via_sim: sim holds the task, composes the opener naturally, "
                        "reveals context progressively — agent never sees raw task.")
    p.add_argument("--runs", type=int, default=1,
                   help="Independent runs per agent condition (default: %(default)s)")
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
    p.add_argument("--skip-score", action="store_true",
                   help="Skip scoring against ground truth")
    p.add_argument("--parallel", action="store_true",
                   help="Run all (condition × run) jobs concurrently using threads")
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

    tasks_jsonl = args.tasks_dir.parent / "tasks.jsonl"
    user_id = "unknown"
    if tasks_jsonl.exists():
        for line in tasks_jsonl.read_text().splitlines():
            entry = json.loads(line)
            if entry.get("task_id") == task_id:
                user_id = entry.get("user_id", "unknown")
                break

    # Output is always rooted at <output>/<task_id>
    task_output = args.output / task_id
    task_output.mkdir(parents=True, exist_ok=True)
    print(f"Output root: {task_output}")

    eval_script = task_dir / "eval.py"
    if not eval_script.exists():
        logger.error(
            "Task %s has no eval.py — task setup is incomplete. "
            "Add eval.py to %s before running.", task_id, task_dir
        )
        return 1
    print(f"[eval] using {eval_script}")

    results: dict[str, list[dict]] = {}
    # Always use the task's final_patch.diff as ground truth reference
    gt_diff_path: Path = task_dir / "final_patch.diff"
    if not gt_diff_path.exists():
        logger.warning("No final_patch.diff found in task dir — scoring will be skipped")
        gt_diff_path = None

    # ── ground_truth ─────────────────────────────────────────────────────────
    if "ground_truth" in conditions:
        patch_path = task_dir / "final_patch.diff"
        patch = patch_path.read_text() if patch_path.exists() else ""
        run_dir = task_output / "ground_truth"
        run_dir.mkdir(parents=True, exist_ok=True)
        gt_diff_saved = run_dir / "submission.diff"
        gt_diff_saved.write_text(patch)
        print(f"[ground_truth] patch: {len(patch)} bytes")

    # ── agent conditions ──────────────────────────────────────────────────────
    _SIM_CONDITIONS = {"with_user", "via_sim"}
    agent_conditions = [c for c in conditions if c in ("without_user", "with_user", "via_sim")]

    if agent_conditions:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from swe_mulacra.simulator.persona import build_persona, load_persona
        from swe_mulacra.simulator.base import NoOpUserSim, UserSim, ViaSimUserSim
        from swe_mulacra.evals.code_behavior.runner import run_condition

        persona: dict[str, str] = {}
        needs_persona = _SIM_CONDITIONS & set(agent_conditions)
        if needs_persona:
            try:
                persona = load_persona(user_id, args.personas_dir)
                print(f"[sim] loaded persona for {user_id}")
            except FileNotFoundError:
                print(f"[sim] building persona for {user_id} ...")
                persona = build_persona(user_id, args.parquet,
                                        output_dir=args.personas_dir)

        def _run_one(condition: str, run_i: int) -> dict:
            run_dir = task_output / f"run_{run_i}"
            run_label = f"{condition} run {run_i}/{args.runs}"
            print(f"\n[{run_label}] starting ...")

            if condition == "without_user":
                sim = NoOpUserSim()
            elif condition == "via_sim":
                sim = ViaSimUserSim(persona, model=args.user_model)
            else:
                sim = UserSim(persona, model=args.user_model)

            patch = run_condition(
                task_id=task_id,
                task_dir=task_dir,
                condition=condition,
                output_dir=run_dir,
                agent_model=args.agent_model,
                user_sim=sim,
                skip_docker_build=args.skip_docker_build,
            )

            entry: dict = {"run": run_i, "patch_bytes": len(patch or ""),
                           "interjections": sim.n_interjections}
            if not patch:
                print(f"[{run_label}] FAILED — no patch")
                return {"condition": condition, **entry}

            print(f"[{run_label}] patch: {len(patch)} bytes, "
                  f"interjections: {sim.n_interjections}")

            if not args.skip_score:
                cand_diff = run_dir / condition / "submission.diff"
                if gt_diff_path and cand_diff.exists():
                    scores = _run_task_eval(task_dir, cand_diff, gt_diff_path)
                    if scores:
                        entry.update(scores)
                        parts = "  ".join(
                            f"{k}={v}" for k, v in scores.items()
                            if not isinstance(v, list)
                        )
                        print(f"[{run_label}] {parts}")
                else:
                    logger.warning("[%s] missing diff for scoring", run_label)

            return {"condition": condition, **entry}

        # Build the list of (condition, run_i) jobs
        jobs = [
            (condition, run_i)
            for condition in agent_conditions
            for run_i in range(1, args.runs + 1)
        ]
        for condition in agent_conditions:
            results[condition] = []

        if args.parallel:
            print(f"Running {len(jobs)} jobs in parallel ...")
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                futures = {pool.submit(_run_one, cond, ri): (cond, ri)
                           for cond, ri in jobs}
                for fut in as_completed(futures):
                    result = fut.result()
                    cond = result.pop("condition")
                    results[cond].append(result)
        else:
            for condition, run_i in jobs:
                result = _run_one(condition, run_i)
                cond = result.pop("condition")
                results[cond].append(result)

        # Sort each condition's runs by run index
        for condition in agent_conditions:
            results[condition].sort(key=lambda r: r["run"])

    # ── Summary ───────────────────────────────────────────────────────────────
    if results:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for condition, runs in results.items():
            print(f"\n{condition} (n={len(runs)}):")
            for r in runs:
                parts = "  ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in r.items()
                    if k not in ("gt_fields", "cand_fields")
                )
                print(f"  run {r['run']}: {parts}")

            # Aggregate numeric metrics across runs
            numeric_keys = [
                k for k in (runs[0] if runs else {})
                if isinstance((runs[0] if runs else {}).get(k), (int, float))
                and k != "run"
            ]
            for key in numeric_keys:
                vals = [r[key] for r in runs if key in r]
                if len(vals) > 1:
                    print(f"  {key}: mean={statistics.mean(vals):.4f} "
                          f"± {statistics.stdev(vals):.4f}")
                elif vals:
                    print(f"  {key}: {vals[0]:.4f}")

        (task_output / "results.json").write_text(
            json.dumps({"task_id": task_id, "results": results}, indent=2)
        )
        print(f"\nResults saved → {task_output}/results.json")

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
# swem-analyze  (screenshot tasks only)
# ─────────────────────────────────────────────────────────────────────────────

def analyze_cli(argv: list[str] | None = None) -> int:
    """swem-analyze — generate comparison images + SSIM table for screenshot tasks."""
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

        if all_scores[condition]:
            best = max(all_scores[condition], key=lambda r: r["ssim"])
            best_src = Path(best["png"])
            dest = args.output / f"{condition}_best.png"
            shutil.copy(best_src, dest)
            print(f"{condition} best: SSIM={best['ssim']:.4f} → {dest.name}")

    panel_files = [
        ("ground_truth.png", "Ground Truth"),
        ("without_user_best.png", "Without User Sim"),
        ("with_user_best.png", "With User Sim"),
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

"""Render histograms of commit patch sizes across the chunked dataset."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "swe-chat"
OUT = DATA / "patch_size_histogram.png"


def main() -> None:
    df = pd.read_parquet(DATA / "chunks_unified.parquet")
    gold = df[df["quality_label"] == "gold"]
    sizes_all = df["patch_len_chars"]
    sizes_gold = gold["patch_len_chars"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # --- 1. Linear histogram (gold tier) ---
    ax = axes[0, 0]
    ax.hist(sizes_gold, bins=50, color="#4caf50", edgecolor="white")
    ax.set_title(f"Gold tier — patch size (linear, n={len(sizes_gold):,})")
    ax.set_xlabel("patch length (chars)")
    ax.set_ylabel("# chunks")
    ax.axvline(sizes_gold.median(), color="red", linestyle="--", linewidth=1,
               label=f"median {sizes_gold.median():,.0f}")
    ax.axvline(sizes_gold.quantile(0.9), color="orange", linestyle="--", linewidth=1,
               label=f"p90 {sizes_gold.quantile(0.9):,.0f}")
    ax.legend()

    # --- 2. Log-scale histogram (gold tier) ---
    ax = axes[0, 1]
    log_bins = np.logspace(np.log10(max(sizes_gold.min(), 100)),
                           np.log10(sizes_gold.max()), 50)
    ax.hist(sizes_gold, bins=log_bins, color="#1e88e5", edgecolor="white")
    ax.set_xscale("log")
    ax.set_title(f"Gold tier — patch size (log-scale, n={len(sizes_gold):,})")
    ax.set_xlabel("patch length (chars, log)")
    ax.set_ylabel("# chunks")

    # --- 3. CDF (gold tier) ---
    ax = axes[1, 0]
    sorted_sizes = np.sort(sizes_gold)
    cdf = np.arange(1, len(sorted_sizes) + 1) / len(sorted_sizes)
    ax.plot(sorted_sizes, cdf * 100, color="#6a1b9a", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_title("Gold tier — patch size CDF")
    ax.set_xlabel("patch length (chars, log)")
    ax.set_ylabel("cumulative % of chunks")
    for q in [0.5, 0.75, 0.9, 0.95, 0.99]:
        v = sizes_gold.quantile(q)
        ax.axvline(v, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)
        ax.text(v, q*100, f" p{int(q*100)}={int(v):,}", fontsize=8, va="center")
    ax.grid(alpha=0.3)

    # --- 4. Bucketed bar (all tiers) ---
    ax = axes[1, 1]
    bins = [0, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000]
    labels = ["<1k", "1-2k", "2-5k", "5-10k", "10-20k", "20-50k", "50-100k", "100-200k"]
    cats_gold = pd.cut(sizes_gold, bins=bins, labels=labels, right=False)
    cats_all = pd.cut(sizes_all, bins=bins, labels=labels, right=False)
    counts_gold = cats_gold.value_counts().reindex(labels, fill_value=0)
    counts_all = cats_all.value_counts().reindex(labels, fill_value=0)

    x = np.arange(len(labels))
    width = 0.4
    ax.bar(x - width/2, counts_all, width, color="#90a4ae", label=f"all chunks (n={len(sizes_all):,})")
    ax.bar(x + width/2, counts_gold, width, color="#4caf50", label=f"gold (n={len(sizes_gold):,})")
    ax.set_title("Patch size buckets — gold vs. all chunks")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("patch length (chars)")
    ax.set_ylabel("# chunks")
    ax.legend()

    fig.suptitle(f"Commit patch sizes — gold tier ({len(sizes_gold):,} chunks)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")

    # Print summary numbers
    print("\n=== Gold tier patch size summary ===")
    print(sizes_gold.describe(percentiles=[.1,.25,.5,.75,.9,.95,.99]).round(0).to_string())
    print(f"\nest. tokens for patch context @ 3.5 chars/token:")
    print(f"  median: {int(sizes_gold.median()/3.5):,}")
    print(f"  p90:    {int(sizes_gold.quantile(.9)/3.5):,}")
    print(f"  p99:    {int(sizes_gold.quantile(.99)/3.5):,}")
    print(f"  max:    {int(sizes_gold.max()/3.5):,}")


if __name__ == "__main__":
    main()

"""Gradient feature stats: magnitude and direction, per feature source.

For each feature source and each prompt (using its N=64 raw rows):
  magnitude : ||g||  (raw, before normalization)
  direction : avg pairwise cosine and avg pairwise dot among the N normalized rows
              (low cosine = diverse directions)

Aggregated across prompts, split by prompt correctness (most-likely correct vs not).
Writes analysis/results/grad_stats.csv and prints a table.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
LOGIT_KS = [1, 16, 32, 64, 128, 256, 512]
FEATURES = ["down", "up", "both"] + [f"logit_k{k}" for k in LOGIT_KS]


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def feat_rows(z, src):
    valid = z["valid"]
    idx = np.where(valid)[0]
    if src == "both":
        return np.concatenate([z["down"][idx], z["up"][idx]], axis=1)
    return z[src][idx]


def pairwise_dir(G):
    """avg pairwise cosine and avg pairwise dot of raw rows G (n,d)."""
    rows = G[np.linalg.norm(G, axis=1) > 1e-8]
    if len(rows) < 2:
        return np.nan, np.nan
    norm = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    cos = norm @ norm.T
    dot = rows @ rows.T
    n = len(rows)
    iu = np.triu_indices(n, k=1)
    return float(cos[iu].mean()), float(dot[iu].mean())


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features", "*.npz")))
    if not files:
        print("No features."); return
    data = [(np.load(f, allow_pickle=True),) for f in files]
    labels = np.array([prompt_label(z[0]) for z in data])

    rows = []
    for src in FEATURES:
        # collect per-prompt aggregates
        # mag_avg : mean ||g|| over the N responses of this prompt
        # mag_var : variance of ||g|| over the N responses (within-prompt dispersion)
        # cos, dot: avg pairwise cosine / dot
        mag_avg, mag_var, coss, dots, lbls = [], [], [], [], []
        for (z,), lb in zip(data, labels):
            G = feat_rows(z, src)
            gmag = np.linalg.norm(G, axis=1)
            gmag = gmag[gmag > 1e-8]
            if gmag.size < 2:
                continue
            cos, dot = pairwise_dir(G)
            mag_avg.append(gmag.mean())
            mag_var.append(gmag.var())            # within-prompt variance of ||g||
            coss.append(cos); dots.append(dot); lbls.append(lb)
        mag_avg = np.array(mag_avg); mag_var = np.array(mag_var)
        coss = np.array(coss); dots = np.array(dots); lbls = np.array(lbls)

        def stats(arr, mask=None):
            a = arr if mask is None else arr[mask]
            a = a[~np.isnan(a)]
            if a.size == 0:
                return (np.nan,) * 3
            return float(a.mean()), float(a.std()), float(np.median(a))

        mc = lbls == 1; mi = lbls == 0
        rec = dict(feature=src, n_prompts=len(mag_avg))
        # mag : per-prompt mean of ||g||  (across-prompt stats)
        # magvar: per-prompt variance of ||g||  (within-prompt dispersion stats)
        for name, arr in (("mag", mag_avg), ("magvar", mag_var),
                          ("cos", coss), ("dot", dots)):
            m, s, md = stats(arr)
            rec[f"{name}_mean"] = round(m, 4)
            rec[f"{name}_std"] = round(s, 4)        # across-prompt std of the per-prompt value
            cm = stats(arr, mc)[0]; im = stats(arr, mi)[0]
            rec[f"{name}_correct"] = round(cm, 4)
            rec[f"{name}_incorrect"] = round(im, 4)
        rows.append(rec)

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results", "grad_stats.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[stats] wrote {out}\n")
    # print compact: mean ||g|| + variance, split by correctness
    cols = ["feature",
            "mag_mean", "mag_correct", "mag_incorrect", "mag_std",
            "magvar_mean", "magvar_correct", "magvar_incorrect",
            "cos_correct", "cos_incorrect"]
    print(df[cols].to_string(index=False))
    print("\nLegend:")
    print("  mag_mean       = mean of (per-prompt mean ||g||)         across prompts")
    print("  mag_std        = std  of (per-prompt mean ||g||)         across prompts")
    print("  mag_correct/incorrect = group means of (per-prompt mean ||g||)")
    print("  magvar_mean    = mean of (per-prompt variance of ||g|| over N responses)")
    print("                   -> high = magnitude jitters a lot WITHIN a single prompt")
    print("  magvar_correct/incorrect = same, split by prompt correctness")


if __name__ == "__main__":
    main()

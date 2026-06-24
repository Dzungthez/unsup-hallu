"""Stack (concat) up_proj gradient features across layers and evaluate G-Vendi.

Pure offline: reads analysis/features_layers/*.npz (already has L16_up..L31_up), concatenates
the chosen layers' feature vectors per response, L2-normalizes, computes Vendi (order 1, N=16),
and reports AUROC + PCC. Compares several layer combos against single-layer baselines.

No model re-run needed.
"""
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402
from importlib import import_module  # noqa: E402
vendi = import_module("02_sweep").vendi

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
N_CAP = 16
ORDER, RIDGE = 1, 1e-3

# Combos to evaluate (each entry: name -> list of feature keys to concat).
COMBOS = {
    "L17 (single)":        ["L17_up"],
    "L18 (single)":        ["L18_up"],
    "L31 (single)":        ["L31_up"],
    "L17+L18":             ["L17_up", "L18_up"],
    "L16+L17":             ["L16_up", "L17_up"],
    "L30+L31 (last-2)":    ["L30_up", "L31_up"],
    "L17+L18+L22":         ["L17_up", "L18_up", "L22_up"],
    "L16+L17+L18+L19":     ["L16_up", "L17_up", "L18_up", "L19_up"],
    "all 16-31 (16 layers)": [f"L{l}_up" for l in range(16, 32)],
    "best-cluster 16-25":  [f"L{l}_up" for l in range(16, 26)],
}


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    print(f"[stack] {len(files)} prompts")
    data = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        if "L17_up" not in z.files:
            continue
        data.append((z, prompt_label(z)))
    labels = np.array([lb for _, lb in data])
    print(f"[stack] correct={labels.sum()}/{len(labels)}\n")

    print(f"{'combo':<24}{'dim':>6}{'AUROC':>9}{'PCC':>8}")
    rows = []
    for name, keys in COMBOS.items():
        scores, labs = [], []
        for z, lb in data:
            idx = np.where(z["valid"])[0][:N_CAP]
            if len(idx) < 2:
                continue
            mats = [z[k][idx] for k in keys]
            G = np.concatenate(mats, axis=1)      # (N, d*len(keys))
            v = vendi(G, ORDER, RIDGE)
            if np.isnan(v):
                continue
            scores.append(-v); labs.append(lb)
        scores = np.array(scores); labs = np.array(labs)
        if len(set(labs.tolist())) < 2:
            continue
        auc = roc_auc_score(labs, scores)
        pcc = spearmanr(scores, labs).correlation
        dim = 1024 * len(keys)
        rows.append((name, dim, auc, pcc))
        print(f"{name:<24}{dim:>6}{auc:>9.4f}{pcc:>8.4f}")

    # save
    import csv
    out = os.path.join(HERE, "results", "stack_layers.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["combo", "dim", "auroc", "pcc"])
        w.writerows(rows)
    print(f"\n[stack] wrote {out}")


if __name__ == "__main__":
    main()

"""Sweep up/down gradient features across layers 16..31; AUROC + PCC per (layer, proj, N).

Reads analysis/features_layers/*.npz. Uses order=1 (best from the main sweep) and a small
ridge; sweeps N in {8,16,32,64}. Writes analysis/results/sweep_layers.csv and prints a
layer x N table per proj.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

sys.path.insert(0, HERE)
from importlib import import_module  # noqa: E402
vendi = import_module("02_sweep").vendi  # reuse the exact Vendi formula

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
LAYERS = list(range(16, 32))
NS = [8, 16, 32, 64]
ORDER = 1
RIDGE = 1e-3


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    if not files:
        print("No features_layers npz."); return
    data = [(np.load(f, allow_pickle=True), None) for f in files]
    data = [(z, prompt_label(z)) for z, _ in data]
    labels_all = np.array([lb for _, lb in data])
    print(f"[sweep_layers] {len(data)} prompts, correct={labels_all.sum()}")

    rows = []
    for layer in LAYERS:
        for proj in ("up", "down"):
            key = f"L{layer}_{proj}"
            for N in NS:
                scores, labels = [], []
                for z, lb in data:
                    if key not in z.files:
                        continue
                    valid = z["valid"]
                    idx = np.where(valid)[0][:N]
                    v = vendi(z[key][idx], ORDER, RIDGE)
                    if np.isnan(v):
                        continue
                    scores.append(-v); labels.append(lb)
                scores = np.array(scores); labels = np.array(labels)
                if len(set(labels.tolist())) < 2 or len(scores) < 5:
                    continue
                rows.append(dict(layer=layer, proj=proj, N=N,
                                 auroc=round(roc_auc_score(labels, scores), 4),
                                 pcc=round(spearmanr(scores, labels).correlation, 4),
                                 n=len(scores)))
        print(f"[sweep_layers] done layer {layer}", flush=True)

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results", "sweep_layers.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[sweep_layers] wrote {out}\n")

    if df.empty:
        print("[sweep_layers] no valid configs (need >=2 label classes). "
              "Run on the full set, not a tiny smoke sample.")
        return

    for proj in ("up", "down"):
        sub = df[df.proj == proj]
        if sub.empty:
            continue
        piv = sub.pivot(index="layer", columns="N", values="auroc")
        print(f"=== {proj}_proj : AUROC (layer x N), order={ORDER} ridge={RIDGE} ===")
        print(piv.to_string())
        print()


if __name__ == "__main__":
    main()

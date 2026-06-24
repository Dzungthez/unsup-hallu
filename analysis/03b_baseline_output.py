"""Offline baseline: EigenScore-Output and Vendi-Output from stored gen_texts.

Reads analysis/features_layers/*.npz (which already store gen_texts per prompt), embeds
each response with nli-roberta-large, and computes the EigenScore-Output (mean log10 of
the covariance eigenvalues) and Vendi-Output (order-1 exp-Shannon) — exactly the embedding
baselines from the main pipeline — so they can be compared against the gradient features
on the SAME 300 prompts. Also re-evaluates the best gradient configs for a side-by-side.

Writes analysis/results/baseline_output.csv and prints a comparison table.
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
sys.path.insert(0, HERE)

from func.metric import getRouge, getEigenIndicatorOutput  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from importlib import import_module  # noqa: E402

vendi = import_module("02_sweep").vendi
rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

SENSIM_PATH = os.path.join(REPO, "data", "weights", "nli-roberta-large")
# gradient configs to compare against (from the layer sweep)
GRAD_CONFIGS = [("L26_up", 16), ("L26_up", 64), ("L22_up", 64),
                ("L16_up", 64), ("L31_up", 64)]
ORDER, RIDGE = 1, 1e-3


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def vendi_output(embeddings, order, ridge):
    """Vendi on output-text embeddings (rows already raw; vendi() normalizes)."""
    return vendi(np.asarray(embeddings, dtype=np.float64), order, ridge)


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    if not files:
        print("No features_layers npz."); return
    print(f"[baseline] {len(files)} prompts; loading nli-roberta-large ...")
    sensim = SentenceTransformer(SENSIM_PATH)

    labels, eig_out, vendi_out = [], [], []
    grad_scores = {c: [] for c in GRAD_CONFIGS}
    grad_labels = {c: [] for c in GRAD_CONFIGS}

    for f in files:
        z = np.load(f, allow_pickle=True)
        lb = prompt_label(z)
        valid = z["valid"]
        idx = np.where(valid)[0]
        texts = [str(t) for t in z["gen_texts"][idx]]
        if len(texts) < 2:
            continue
        # embedding baselines
        emb = np.array([sensim.encode(t) for t in texts])
        eo, _ = getEigenIndicatorOutput(texts, sensim)
        vo = vendi_output(emb, ORDER, RIDGE)
        labels.append(lb)
        eig_out.append(-eo)          # high eigenscore = hallucinate -> negate
        vendi_out.append(-vo)
        # gradient configs
        for (key, N) in GRAD_CONFIGS:
            if key not in z.files:
                continue
            gi = idx[:N]
            v = vendi(z[key][gi], ORDER, RIDGE)
            if not np.isnan(v):
                grad_scores[(key, N)].append(-v)
                grad_labels[(key, N)].append(lb)

    labels = np.array(labels)
    rows = []

    def add(name, scores, labs):
        scores = np.array(scores); labs = np.array(labs)
        if len(set(labs.tolist())) < 2:
            return
        rows.append(dict(metric=name, auroc=round(roc_auc_score(labs, scores), 4),
                         pcc=round(spearmanr(scores, labs).correlation, 4), n=len(scores)))

    add("EigenScore-Output", eig_out, labels)
    add("Vendi-Output", vendi_out, labels)
    for (key, N) in GRAD_CONFIGS:
        add(f"{key}_N{N}", grad_scores[(key, N)], grad_labels[(key, N)])

    df = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    out = os.path.join(HERE, "results", "baseline_output.csv")
    df.to_csv(out, index=False)
    print(f"\n[baseline] wrote {out}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

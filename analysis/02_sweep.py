"""Sweep G-Vendi over (feature_source, N, order, ridge); compute AUROC + PCC per config.

Reads analysis/features/*.npz (one per prompt, each with N=64 raw feature rows per source).
For each prompt and config: take the first N valid rows, L2-normalize, compute the Vendi
score (order 1 or 2) with the given ridge -> one scalar per prompt. Higher Vendi = more
diverse = more likely hallucinate, so we NEGATE for the "higher=correct" AUROC convention.

Correctness label per prompt = (most-likely response correct), already stored as correct[0]
... but we use a prompt-level label: ROUGE-L of the most_likely vs answer (>0.5). That label
is the same one used in the main eval. We recompute it from stored text for consistency.

Writes analysis/results/sweep.csv.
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

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

LOGIT_KS = [1, 16, 32, 64, 128, 256, 512]
FEATURES = ["down", "up", "both"] + [f"logit_k{k}" for k in LOGIT_KS]
NS = [8, 16, 32, 64]
ORDERS = [1, 2]
RIDGES = [1e-6, 1e-3, 1e-2, 1e-1, 0.5, 1.0]


def vendi(G, order, ridge):
    """G: (n, d) raw rows. Normalize rows, then compute the order-1/2 Vendi score of the
    d-by-d covariance spectrum  K = (G^T G + ridge·I_d)/(n + ridge·d).

    Since n << d, we get the n nonzero eigenvalues of G^T G from the n-by-n Gram matrix
    (same nonzero spectrum), then K's full spectrum is those n values shifted by ridge,
    plus (d-n) eigenvalues equal to ridge — all divided by (n + ridge·d). This is exact
    and avoids a d×d eigendecomposition."""
    rows = [g for g in G if np.linalg.norm(g) > 1e-8]
    if len(rows) < 2:
        return np.nan
    G = np.stack(rows).astype(np.float64)
    G = G / np.linalg.norm(G, axis=1, keepdims=True)
    n, d = G.shape
    gram = G @ G.T                              # (n, n), same nonzero eigvals as G^T G
    gram = 0.5 * (gram + gram.T)
    ev = np.clip(np.linalg.eigvalsh(gram), 0.0, None)   # n eigenvalues >= 0
    denom = n + ridge * d
    lam_nonzero = (ev + ridge) / denom          # n eigenvalues of K from nonzero block
    lam_tail = ridge / denom                    # (d - n) eigenvalues of K
    # normalize the full spectrum to a probability distribution
    total = lam_nonzero.sum() + (d - n) * lam_tail
    p_nonzero = lam_nonzero / total
    p_tail = lam_tail / total                   # each of the (d-n) tail eigenvalues
    if order == 1:
        ent = -np.sum(p_nonzero * np.log(np.clip(p_nonzero, 1e-12, None)))
        if d > n and p_tail > 0:
            ent += -(d - n) * p_tail * np.log(p_tail)
        return float(np.exp(ent))
    # order 2: 1 / sum p^2
    s2 = np.sum(p_nonzero ** 2) + (d - n) * (p_tail ** 2)
    return float(1.0 / s2)


def prompt_label(z):
    gen = str(z["most_likely"])
    gt = str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def feature_matrix(z, src, N):
    """Return first-N rows for a feature source (handles 'both' = concat down+up)."""
    valid = z["valid"]
    idx = np.where(valid)[0][:N]
    if src == "both":
        d = np.concatenate([z["down"][idx], z["up"][idx]], axis=1)
        return d
    return z[src][idx]


def main():
    feat_dir = os.path.join(HERE, "features")
    files = sorted(glob.glob(os.path.join(feat_dir, "*.npz")))
    if not files:
        print(f"No feature npz in {feat_dir}")
        return
    print(f"[sweep] {len(files)} prompts")

    # Pre-load labels and raw arrays once.
    data = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        data.append((z, prompt_label(z)))
    labels_all = np.array([lb for _, lb in data])
    print(f"[sweep] correct(most-likely)={labels_all.sum()}/{len(labels_all)}")

    rows = []
    for src in FEATURES:
        for N in NS:
            for order in ORDERS:
                for ridge in RIDGES:
                    scores, labels = [], []
                    for z, lb in data:
                        G = feature_matrix(z, src, N)
                        v = vendi(G, order, ridge)
                        if np.isnan(v):
                            continue
                        scores.append(-v)        # negate: high vendi = hallucinate
                        labels.append(lb)
                    scores = np.array(scores); labels = np.array(labels)
                    if len(set(labels.tolist())) < 2 or len(scores) < 5:
                        continue
                    auroc = roc_auc_score(labels, scores)
                    pcc = spearmanr(scores, labels).correlation
                    rows.append(dict(feature=src, N=N, order=order, ridge=ridge,
                                     auroc=round(auroc, 4), pcc=round(pcc, 4), n=len(scores)))
        print(f"[sweep] done {src}", flush=True)

    df = pd.DataFrame(rows)
    out = os.path.join(HERE, "results", "sweep.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[sweep] wrote {out} ({len(df)} configs)")

    # quick top-10 by AUROC
    print("\nTop 10 configs by AUROC:")
    print(df.sort_values("auroc", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()

"""Paired bootstrap CI for the top metrics on the SAME 300 prompts.

Recomputes per-prompt scores for L26_up (N=16), EigenScore-Output and Vendi-Output, then:
  - bootstrap (resample prompts with replacement) -> AUROC distribution per metric -> 95% CI
  - paired bootstrap of AUROC DIFFERENCES (same resampled indices) -> CI + p-value
    for "is metric A's AUROC really different from B's?"

Needs the same embeddings as the baseline, so it re-embeds with nli-roberta-large.
Writes analysis/results/bootstrap.txt.
"""
import glob
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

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
ORDER, RIDGE = 1, 1e-3
N_BOOT = 5000
SEED = 0


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    print(f"[bootstrap] {len(files)} prompts; loading embedder ...")
    sensim = SentenceTransformer(SENSIM_PATH)

    labels = []
    scores = {"L26_up_N16": [], "EigenScore-Output": [], "Vendi-Output": []}
    for f in files:
        z = np.load(f, allow_pickle=True)
        idx = np.where(z["valid"])[0]
        texts = [str(t) for t in z["gen_texts"][idx]]
        if len(texts) < 2 or "L26_up" not in z.files:
            continue
        emb = np.array([sensim.encode(t) for t in texts])
        eo, _ = getEigenIndicatorOutput(texts, sensim)
        scores["EigenScore-Output"].append(-eo)
        scores["Vendi-Output"].append(-vendi(emb.astype(np.float64), ORDER, RIDGE))
        scores["L26_up_N16"].append(-vendi(z["L26_up"][idx[:16]], ORDER, RIDGE))
        labels.append(prompt_label(z))

    y = np.array(labels)
    S = {k: np.array(v) for k, v in scores.items()}
    names = list(S.keys())
    n = len(y)
    rng = np.random.default_rng(SEED)

    point = {k: roc_auc_score(y, S[k]) for k in names}

    # bootstrap resamples (shared indices across metrics for paired comparison)
    boot = {k: np.empty(N_BOOT) for k in names}
    idxs = rng.integers(0, n, size=(N_BOOT, n))
    for b in range(N_BOOT):
        ix = idxs[b]
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == len(yb):
            for k in names:
                boot[k][b] = np.nan
            continue
        for k in names:
            boot[k][b] = roc_auc_score(yb, S[k][ix])

    lines = [f"Paired bootstrap (N={N_BOOT}, prompts={n}, correct={int(y.sum())})\n"]
    lines.append(f"{'metric':<20}{'AUROC':>8}{'95% CI':>22}")
    for k in names:
        bk = boot[k][~np.isnan(boot[k])]
        lo, hi = np.percentile(bk, [2.5, 97.5])
        lines.append(f"{k:<20}{point[k]:>8.4f}   [{lo:.4f}, {hi:.4f}]")

    lines.append("\nPairwise AUROC differences (A - B), paired bootstrap:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = boot[a] - boot[b]
            diff = diff[~np.isnan(diff)]
            d0 = point[a] - point[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            # two-sided p: fraction of bootstrap diffs on the opposite side of 0
            p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
            sig = "SIGNIFICANT" if (lo > 0 or hi < 0) else "not sig."
            lines.append(f"  {a} - {b}: {d0:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  p={p:.3f}  {sig}")

    text = "\n".join(lines)
    out = os.path.join(HERE, "results", "bootstrap.txt")
    with open(out, "w") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"\n[bootstrap] wrote {out}")


if __name__ == "__main__":
    main()

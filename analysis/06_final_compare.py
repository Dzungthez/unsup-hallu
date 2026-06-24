"""Final comparison on the extended set (up to ~1500 prompts).

Reads:
  features_layers/*.npz   -> gradient features (L26_up etc.)
  features_hidden/*.npz   -> last-token hidden state at middle layer (TRUE EigenScore feature)
  gen_texts in features_layers -> nli-roberta-large embeddings (EigenScore-Output)

Computes per-prompt scores for the 5 metrics, paired bootstrap CI for AUROC and pairwise
differences. Writes analysis/results/final_compare.txt.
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


def eigenscore_from_hidden(H_mat):
    """Apply getEigenIndicator_v0's formula: cov across N samples, mean(log10(eigvals))."""
    alpha = 1e-3
    if H_mat.shape[0] < 2:
        return np.nan
    cov = np.cov(H_mat)            # (N, N)
    _, s, _ = np.linalg.svd(cov + alpha * np.eye(cov.shape[0]))
    return float(np.mean(np.log10(s)))


def vendi_from_hidden(H_mat):
    return vendi(H_mat.astype(np.float64), ORDER, RIDGE)


def main():
    lay_files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    hid_dir = os.path.join(HERE, "features_hidden")
    print(f"[final] {len(lay_files)} prompts in features_layers; loading embedder ...")
    sensim = SentenceTransformer(SENSIM_PATH)

    labels = []
    S = {"L17_up_N16": [], "L26_up_N16": [],
         "EigenScore-Output": [], "Vendi-Output": [],
         "EigenScore-Hidden": [], "Vendi-Hidden": []}

    have_hidden = 0
    N_CAP = 16  # practical setting: limit every metric to the first 16 valid responses
    for fpath in lay_files:
        z = np.load(fpath, allow_pickle=True)
        idx = np.where(z["valid"])[0]
        if len(idx) < 2 or "L26_up" not in z.files:
            continue
        idx_n = idx[:N_CAP]                                  # fair-N cap
        texts = [str(t) for t in z["gen_texts"][idx_n]]
        emb = np.array([sensim.encode(t) for t in texts])
        eo, _ = getEigenIndicatorOutput(texts, sensim)
        vo = vendi(emb.astype(np.float64), ORDER, RIDGE)
        v_l17 = vendi(z["L17_up"][idx_n], ORDER, RIDGE)
        v_l26 = vendi(z["L26_up"][idx_n], ORDER, RIDGE)

        # hidden state baseline (optional, present only if 01c was run)
        hpath = os.path.join(hid_dir, os.path.basename(fpath))
        if os.path.exists(hpath):
            hz = np.load(hpath)
            h_mat = hz["h_mid"][idx_n]                       # fair-N cap
            es_h = eigenscore_from_hidden(h_mat)
            ve_h = vendi_from_hidden(h_mat)
            have_hidden += 1
        else:
            es_h = np.nan; ve_h = np.nan

        labels.append(prompt_label(z))
        S["L17_up_N16"].append(-v_l17)
        S["L26_up_N16"].append(-v_l26)
        S["EigenScore-Output"].append(-eo)
        S["Vendi-Output"].append(-vo)
        S["EigenScore-Hidden"].append(-es_h if not np.isnan(es_h) else np.nan)
        S["Vendi-Hidden"].append(-ve_h if not np.isnan(ve_h) else np.nan)

    y = np.array(labels)
    n = len(y)
    print(f"[final] usable prompts={n}, with hidden-state={have_hidden}")
    keep = []
    for k, vlist in S.items():
        arr = np.array(vlist)
        if np.isnan(arr).any():
            print(f"  [drop {k}]: {int(np.isnan(arr).sum())}/{n} NaN (hidden missing)")
            continue
        S[k] = arr; keep.append(k)
    S = {k: S[k] for k in keep}

    rng = np.random.default_rng(SEED)
    point = {k: roc_auc_score(y, S[k]) for k in S}
    boot = {k: np.empty(N_BOOT) for k in S}
    idxs = rng.integers(0, n, size=(N_BOOT, n))
    for b in range(N_BOOT):
        ix = idxs[b]
        yb = y[ix]
        if yb.sum() == 0 or yb.sum() == len(yb):
            for k in S:
                boot[k][b] = np.nan
            continue
        for k in S:
            boot[k][b] = roc_auc_score(yb, S[k][ix])

    out_lines = [f"Final comparison (n={n}, correct={int(y.sum())}, bootstrap={N_BOOT})\n"]
    out_lines.append(f"{'metric':<22}{'AUROC':>8}{'95% CI':>22}")
    order = sorted(S.keys(), key=lambda k: -point[k])
    for k in order:
        bk = boot[k][~np.isnan(boot[k])]
        lo, hi = np.percentile(bk, [2.5, 97.5])
        out_lines.append(f"{k:<22}{point[k]:>8.4f}   [{lo:.4f}, {hi:.4f}]")

    out_lines.append("\nPairwise AUROC differences (paired bootstrap):")
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            a, b = order[i], order[j]
            diff = boot[a] - boot[b]; diff = diff[~np.isnan(diff)]
            d0 = point[a] - point[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = 2 * min((diff <= 0).mean(), (diff >= 0).mean())
            sig = "SIG" if (lo > 0 or hi < 0) else "ns"
            out_lines.append(f"  {a:<22} - {b:<22} {d0:+.4f}  CI[{lo:+.4f},{hi:+.4f}]  p={p:.3f}  {sig}")

    text = "\n".join(out_lines)
    out = os.path.join(HERE, "results", "final_compare.txt")
    with open(out, "w") as f:
        f.write(text)
    print("\n" + text)
    print(f"\n[final] wrote {out}")


if __name__ == "__main__":
    main()

"""Cross-layer direction analysis of up_proj gradient features.

Two questions:
 (A) Are the SAME response's gradient features similar ACROSS layers?
     -> per response, cosine between layer-i and layer-j feature vectors.
        High = layers are redundant (explains why concat doesn't help).
 (B) Does that cross-layer alignment differ for correct vs incorrect prompts?

Reads analysis/features_layers/*.npz (raw up_proj features per layer), no model re-run.
Prints a layer x layer mean-cosine matrix, plus adjacent-layer cosine vs correctness.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from func.metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
LAYERS = list(range(16, 32))
N_CAP = 16


def prompt_label(z):
    gen, gt = str(z["most_likely"]), str(z["answer"])
    add = list(z["additional"]) if z["additional"].ndim else []
    r = getRouge(rouge, gen, gt)
    for a in add:
        r = max(r, getRouge(rouge, gen, str(a)))
    return 1 if r > 0.5 else 0


def main():
    files = sorted(glob.glob(os.path.join(HERE, "features_layers", "*.npz")))
    print(f"[xlayer] {len(files)} prompts")

    nL = len(LAYERS)
    # accumulate sum of per-response cross-layer cosine over all (prompt, response)
    cos_sum = np.zeros((nL, nL))
    cos_cnt = 0
    # adjacent-layer cosine per prompt, split by correctness
    adj_corr, adj_incorr = [], []

    for f in files:
        z = np.load(f, allow_pickle=True)
        if "L17_up" not in z.files:
            continue
        lb = prompt_label(z)
        idx = np.where(z["valid"])[0][:N_CAP]
        if len(idx) < 2:
            continue
        # stack layer features: (nL, n_resp, d)
        F = np.stack([z[f"L{l}_up"][idx] for l in LAYERS], axis=0).astype(np.float64)
        # normalize each (layer, response) vector
        norms = np.linalg.norm(F, axis=2, keepdims=True)
        norms[norms < 1e-8] = 1.0
        Fn = F / norms
        # per response r: cosine between layers i,j = <Fn[i,r], Fn[j,r]>
        # average over responses -> (nL, nL)
        # einsum: for each pair (i,j) and response r, dot product, then mean over r
        cos_ij = np.einsum("ird,jrd->ij", Fn, Fn) / Fn.shape[1]
        cos_sum += cos_ij
        cos_cnt += 1
        # adjacent-layer mean cosine for this prompt (mean over consecutive layer pairs & responses)
        adj = np.mean([cos_ij[k, k + 1] for k in range(nL - 1)])
        (adj_corr if lb == 1 else adj_incorr).append(adj)

    cos_mean = cos_sum / cos_cnt
    print(f"[xlayer] aggregated over {cos_cnt} prompts\n")

    # print layer x layer cosine matrix (compact: every other layer)
    show = list(range(0, nL, 1))
    print("Cross-layer cosine of the SAME response's up_proj gradient (mean over responses & prompts):")
    hdr = "      " + "".join(f"L{LAYERS[j]:>6}" for j in show)
    print(hdr)
    for i in show:
        row = f"L{LAYERS[i]:>4} " + "".join(f"{cos_mean[i,j]:>6.2f}" for j in show)
        print(row)

    print("\nAdjacent-layer cosine (consecutive layers), by correctness:")
    print(f"  correct prompts   : mean={np.mean(adj_corr):.4f}  (n={len(adj_corr)})")
    print(f"  incorrect prompts : mean={np.mean(adj_incorr):.4f}  (n={len(adj_incorr)})")

    # also: how fast does similarity decay with layer distance?
    print("\nMean cosine vs layer distance (averaged over all pairs at that gap):")
    for gap in range(1, nL):
        vals = [cos_mean[i, i + gap] for i in range(nL - gap)]
        print(f"  gap={gap:>2} layers: {np.mean(vals):.3f}")


if __name__ == "__main__":
    main()

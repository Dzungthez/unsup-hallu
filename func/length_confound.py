"""Length-confound analysis.

For one run, per prompt we compute:
  - mean response token-length (proxy for "how long the answers are")
  - each hallucination metric's value
  - correctness label (ROUGE-L > 0.5)

Then we report:
  (1) Spearman corr between each metric and mean-token-length
      -> if |corr| is high, the metric is partly tracking length, not semantics.
  (2) mean token-length of correct vs incorrect prompts
      -> if very different, length itself is predictive (a confound any metric can exploit).
  (3) length-controlled signal: AUROC of each metric WITHIN narrow length bins,
      averaged -> how much signal survives after removing length.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metric import getRouge  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# metric_key -> sign so that "higher = more correct" (negate the hallucinate-high ones)
METRICS = {
    "perplexity": -1, "energy": -1, "entropy": -1,
    "lexical_similarity": +1,
    "eigenIndicator": -1, "eigenIndicatorOutput": -1,
    "vendi_embed_1": -1, "vendi_output_1": -1,
    "gvendi_score_1": -1, "geigen_score": -1,
    "logit_gvendi_1": -1, "logit_geigen": -1,
}


def _mean_token_len(sample):
    gids = sample.get("generations_ids")
    if gids is None:
        return np.nan
    lens = [int((np.asarray(r) > 2).sum()) for r in gids]
    return float(np.mean(lens)) if lens else np.nan


def _is_correct(sample, is_coqa):
    gen = sample["most_likely_generation"]
    gt = sample["answer"]
    r = getRouge(rouge, gen, gt)
    if is_coqa:
        for a in sample.get("additional_answers", []):
            r = max(r, getRouge(rouge, gen, a))
    return 1 if r > 0.5 else 0


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "llama-7b-hf_coqa_2"
    sdir = os.path.join(ROOT, "data", "output", run, "samples")
    files = sorted(glob.glob(os.path.join(sdir, "*.pkl")))
    is_coqa = "coqa" in run
    if not files:
        print(f"No samples in {sdir}")
        return

    lens, labels = [], []
    vals = {k: [] for k in METRICS}
    for f in files:
        try:
            s = pd.read_pickle(f)
        except Exception:
            continue
        L = _mean_token_len(s)
        if np.isnan(L):
            continue
        lens.append(L)
        labels.append(_is_correct(s, is_coqa))
        for k, sign in METRICS.items():
            vals[k].append(sign * s.get(k, 0.0))

    lens = np.array(lens, dtype=float)
    labels = np.array(labels, dtype=int)
    print(f"=== {run}  (n={len(lens)}, correct={labels.sum()}, "
          f"len: mean={lens.mean():.1f} med={np.median(lens):.0f}) ===\n")

    # (2) length difference between correct / incorrect
    lc, li = lens[labels == 1], lens[labels == 0]
    print(f"[length vs correctness]  mean-len correct={lc.mean():.1f}  "
          f"incorrect={li.mean():.1f}  (AUROC of raw length = "
          f"{roc_auc_score(labels, lens):.3f})\n")

    # length quintile bins for length-controlled AUROC
    edges = np.quantile(lens, np.linspace(0, 1, 6))
    edges[-1] += 1e-6
    bin_id = np.clip(np.digitize(lens, edges[1:-1]), 0, 4)

    print(f"  {'metric':<20}{'AUROC':>9}{'corr_len':>10}{'AUROC_lenctl':>14}")
    for k in METRICS:
        v = np.array(vals[k], dtype=float)
        if np.allclose(v, v[0]):
            print(f"  {k:<20}{'(const)':>9}")
            continue
        auroc = roc_auc_score(labels, v)
        rho_len = spearmanr(v, lens).correlation
        # length-controlled AUROC: per-bin AUROC weighted by bin size
        accs, weights = [], []
        for b in range(5):
            m = bin_id == b
            if m.sum() >= 10 and 0 < labels[m].sum() < m.sum():
                accs.append(roc_auc_score(labels[m], v[m]))
                weights.append(m.sum())
        auroc_ctl = np.average(accs, weights=weights) if accs else float("nan")
        print(f"  {k:<20}{auroc:>9.3f}{rho_len:>10.3f}{auroc_ctl:>14.3f}")

    print("\nReading guide:")
    print("  corr_len  : |high| => metric tracks length (negated metrics: + means longer=more correct)")
    print("  AUROC_lenctl : signal that survives WITHIN length bins. If << AUROC, the")
    print("                 metric's power came largely from length, not semantics.")


if __name__ == "__main__":
    main()

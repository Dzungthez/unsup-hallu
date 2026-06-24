"""Recompute gradient-based metrics offline from saved per-sample pkls.

This avoids re-running the model: it only works if generation was run with
--save_grad_features (so each pkl has 'grad_features' (N,d) and 'grad_valid' (N,)).

It loads every sample, recomputes G-Vendi / G-EigenScore (or any new metric you add
to METRICS below) from the stored gradient features, writes the new scalar(s) back
into the same pkl, and re-saves atomically.

Usage:
    python recompute_grad_metrics.py <run_dir>
    e.g. python recompute_grad_metrics.py ../data/output/llama-7b-hf_coqa_0
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gvendi import compute_gvendi, compute_geigenscore


def _features_from_sample(sample):
    """Return list of (d,) feature vectors (None for invalid rows), or None if absent."""
    if "grad_features" not in sample:
        return None
    mat = sample["grad_features"]
    valid = sample.get("grad_valid", np.ones(len(mat), dtype=bool))
    return [mat[i] if valid[i] else None for i in range(len(mat))]


# Each entry: output_key -> function(list_of_features) -> scalar.
# Add new gradient-based metrics here; they will be recomputed and stored offline.
METRICS = {
    "gvendi_score_1": lambda feats: compute_gvendi(feats)[0],
    "gvendi_score_2": lambda feats: compute_gvendi(feats)[1],
    "geigen_score": lambda feats: compute_geigenscore(feats),
}


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "../data/output/llama-7b-hf_coqa_0"
    samples_dir = os.path.join(run_dir, "samples")
    files = sorted(glob.glob(os.path.join(samples_dir, "*.pkl")))
    if not files:
        print(f"No sample pkls in {samples_dir}")
        return

    n_ok, n_skip = 0, 0
    for path in files:
        sample = pd.read_pickle(path)
        feats = _features_from_sample(sample)
        if feats is None:
            n_skip += 1
            continue
        for key, fn in METRICS.items():
            sample[key] = fn(feats)
        tmp = f"{path}.tmp.{os.getpid()}"
        pd.to_pickle(sample, tmp)
        os.replace(tmp, path)
        n_ok += 1

    print(f"Recomputed {len(METRICS)} metrics for {n_ok} samples; "
          f"skipped {n_skip} (no grad_features). Now run: python evalFunc.py")
    if n_skip and not n_ok:
        print("NOTE: no sample had grad_features — re-run generation with --save_grad_features.")


if __name__ == "__main__":
    main()

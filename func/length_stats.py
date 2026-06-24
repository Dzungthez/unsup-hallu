"""Length-distribution analysis of generated responses across runs.

For each run dir's samples, gather every response's token-length (#non-pad ids) and
char-length (len(text)), then print percentile stats. Useful for spotting a
length confound in the gradient metrics.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "output")


def _resp_lengths(sample):
    """Return (token_lens, char_lens) lists over the N responses of one sample."""
    texts = sample.get("generations", [])
    char_lens = [len(t) for t in texts]
    tok_lens = []
    gids = sample.get("generations_ids")
    if gids is not None:
        for row in gids:
            row = np.asarray(row)
            # count non-eos/pad tokens (ids > 2 mirrors get_num_tokens in the pipeline)
            tok_lens.append(int((row > 2).sum()))
    return tok_lens, char_lens


def _stats(arr, label):
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        print(f"  {label}: (none)")
        return
    pct = np.percentile(a, [0, 10, 25, 50, 75, 90, 100])
    print(f"  {label}: n={a.size}  mean={a.mean():.1f}  std={a.std():.1f}  "
          f"min={pct[0]:.0f} p10={pct[1]:.0f} p25={pct[2]:.0f} med={pct[3]:.0f} "
          f"p75={pct[4]:.0f} p90={pct[5]:.0f} max={pct[6]:.0f}")


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else "*"
    run_dirs = sorted(glob.glob(os.path.join(OUT, pattern, "samples")))
    if not run_dirs:
        print(f"No runs matching {pattern} under {OUT}")
        return
    for sdir in run_dirs:
        run = os.path.basename(os.path.dirname(sdir))
        files = sorted(glob.glob(os.path.join(sdir, "*.pkl")))
        if not files:
            continue
        tok_all, char_all, per_sample_mean_tok = [], [], []
        for f in files:
            try:
                s = pd.read_pickle(f)
            except Exception:
                continue
            tl, cl = _resp_lengths(s)
            tok_all.extend(tl)
            char_all.extend(cl)
            if tl:
                per_sample_mean_tok.append(np.mean(tl))
        print(f"\n=== {run}  ({len(files)} samples, {len(tok_all)} responses) ===")
        _stats(tok_all, "token-len/response")
        _stats(char_all, "char-len/response ")
        _stats(per_sample_mean_tok, "mean-token-len/prompt")


if __name__ == "__main__":
    main()

"""Assemble sweep.csv + grad_stats.csv into a readable REPORT.md."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")


def md_table(df):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in df.columns) + " |")
    return "\n".join(out)


def main():
    sweep = pd.read_csv(os.path.join(RES, "sweep.csv"))
    stats = pd.read_csv(os.path.join(RES, "grad_stats.csv"))

    lines = ["# G-Vendi Grid Analysis Report\n"]
    lines.append(f"Configs swept: {len(sweep)}. Prompts: {sweep['n'].max()}.\n")

    # 1) best config per feature source
    lines.append("## Best AUROC per feature source\n")
    best = sweep.loc[sweep.groupby("feature")["auroc"].idxmax()].sort_values("auroc", ascending=False)
    lines.append(md_table(best[["feature", "N", "order", "ridge", "auroc", "pcc"]]))
    lines.append("")

    # 2) overall top 15
    lines.append("## Top 15 configs overall\n")
    lines.append(md_table(sweep.sort_values("auroc", ascending=False).head(15)
                          [["feature", "N", "order", "ridge", "auroc", "pcc"]]))
    lines.append("")

    # 3) effect of N (best over order/ridge per feature×N)
    lines.append("## AUROC vs N (best over order & ridge)\n")
    piv = sweep.groupby(["feature", "N"])["auroc"].max().unstack("N")
    lines.append(md_table(piv.round(4).reset_index()))
    lines.append("")

    # 4) effect of ridge (best over N/order)
    lines.append("## AUROC vs ridge (best over N & order)\n")
    piv = sweep.groupby(["feature", "ridge"])["auroc"].max().unstack("ridge")
    lines.append(md_table(piv.round(4).reset_index()))
    lines.append("")

    # 5) order 1 vs 2 (best over N/ridge)
    lines.append("## AUROC: order 1 vs 2 (best over N & ridge)\n")
    piv = sweep.groupby(["feature", "order"])["auroc"].max().unstack("order")
    piv.columns = [f"order{c}" for c in piv.columns]
    lines.append(md_table(piv.round(4).reset_index()))
    lines.append("")

    # 6) gradient stats
    lines.append("## Gradient magnitude & direction stats\n")
    cols = ["feature", "mag_mean", "mag_correct", "mag_incorrect",
            "cos_mean", "cos_correct", "cos_incorrect", "dot_mean"]
    lines.append(md_table(stats[cols]))
    lines.append("\n*cos = avg pairwise cosine of the N gradient directions per prompt "
                 "(lower = more diverse). Split by most-likely correctness.*\n")

    out = os.path.join(RES, "REPORT.md")
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print(f"[report] wrote {out}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

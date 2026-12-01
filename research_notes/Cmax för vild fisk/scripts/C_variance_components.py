"""Variance components of the single-stomach rate ratio x (evacuation rate / lab Cmax):
quarter, haul within quarter, fish within haul. Reuses C_ices_daily_ration.load/rates
(content cap 20 % BW, prey E 4.2 kJ/g). Method-of-moments one-way components on hauls
with >= 5 fish: within = pooled within-haul variance; between-haul (within quarter) =
var(haul means about their quarter mean) - within / n_harmonic; quarter = variance of
quarter means weighted by fish. Shares of the total variance of x. Also the share of the
mean gap (1 - mean x) carried by fish-days with x < 1 vs x >= 1.

Run: python3 -I scripts/C_variance_components.py PATH_TO_all_DIR > tables/C_variance_components_stdout.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from C_ices_daily_ration import load, rates  # noqa: E402


def comps(g):
    hh = g.groupby("tblHaulID").filter(lambda s: len(s) >= 5)
    if hh.tblHaulID.nunique() < 10:
        return None
    within = hh.groupby("tblHaulID").x_lab.var(ddof=1).mean()
    nh = hh.groupby("tblHaulID").size()
    n_harm = len(nh) / (1.0 / nh).sum()
    hm = hh.groupby(["quarter", "tblHaulID"]).x_lab.mean().reset_index()
    hm["dev"] = hm.x_lab - hm.groupby("quarter").x_lab.transform("mean")
    between = max(hm.dev.var(ddof=1) - within / n_harm, 0.0)
    qm = hh.groupby("quarter").x_lab.agg(["mean", "size"])
    mu = (qm["mean"] * qm["size"]).sum() / qm["size"].sum()
    quarter = ((qm["mean"] - mu) ** 2 * qm["size"]).sum() / qm["size"].sum()
    tot = within + between + quarter
    return dict(hauls=len(nh), fish=len(hh), n_harm=n_harm, within=within / tot,
                between=between / tot, quarter=quarter / tot, total_var=tot, mean=hh.x_lab.mean())


def main(path):
    raw, _ = load(Path(path))
    df = rates(raw[raw.pct_bw <= 20.0])
    for sp, regs, lab in (("cod", ["NorthSea", "Skagerrak", "Kattegat"], "NS+Sk+Kat"),
                          ("cod", ["Baltic"], "Baltic"),
                          ("whiting", ["NorthSea", "Skagerrak", "Kattegat"], "NS+Sk+Kat")):
        g = df[(df.species == sp) & df.region.isin(regs)]
        c = comps(g)
        print(f"== {sp} {lab}")
        if c:
            print("  hauls {hauls} fish {fish} n_harm {n_harm:.1f} mean x {mean:.2f} total var {total_var:.3f}".format(**c))
            print("  variance shares: fish within haul {within:.2f}, haul within quarter {between:.2f}, "
                  "quarter {quarter:.2f}".format(**c))
        x = g.x_lab.to_numpy()
        lo, hi = x[x < 1], x[x >= 1]
        print(f"  all fish n {len(x)}: mean {x.mean():.3f}; share of fish x>=1 {len(hi) / len(x):.3f} "
              f"carrying {hi.sum() / x.sum():.3f} of the eaten energy; mean x of the rest {lo.mean():.3f}")
        print(f"  capped at 1 (a Type I cap at lab Cmax, Armstrong & Schindler's C(x)): mean {np.minimum(x, 1).mean():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

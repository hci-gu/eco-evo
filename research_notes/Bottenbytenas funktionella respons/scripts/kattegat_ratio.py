"""Kattegat stations (Hinz et al. 2017 Dryad, reanalysed in research_notes/"Mattnad hos bottenbyten"):
flatfish condition against prey density B, consumer density P and the ratio B/P.

Condition is a residual of log weight at length (an integrator of past intake, not intake).
Each fit: weighted OLS (weights n fish), condition = c0 + c1 ln(driver). Reports slope, 95 % CI,
R2, and a two-driver fit (ln B and ln P together). The question: does a flat response to B
(saturation) hold once consumer density is controlled, or is the signal a ratio (per-fish
availability: depletion / competition)?
Usage: python3 -I kattegat_ratio.py <kattegat_stations.csv>
"""
import sys, csv, math
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
B = np.array([float(r["B_prey_gm2"]) for r in rows])
P = np.array([float(r["P_consumers_kg_haul"]) for r in rows])
S = np.array([float(r["swept_per_yr"]) for r in rows])
print(f"stations {len(rows)}; B_prey {B.min():.0f}-{B.max():.0f} g/m2 (x{B.max()/B.min():.1f}); "
      f"consumers {P.min():.1f}-{P.max():.1f} kg/haul (x{P.max()/P.min():.1f}); "
      f"B/P x{(B/P).max()/(B/P).min():.1f}")
print(f"corr(lnB, lnP) {np.corrcoef(np.log(B), np.log(P))[0,1]:.2f}; corr(lnP, swept) {np.corrcoef(np.log(P), S)[0,1]:.2f}")

T975 = {13: 2.160, 12: 2.179, 11: 2.201, 10: 2.228, 9: 2.262, 8: 2.306, 7: 2.365, 6: 2.447, 5: 2.571, 4: 2.776, 3: 3.182}


def wls(X, y, w):
    W = np.sqrt(w)
    Xw, yw = X * W[:, None], y * W
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    res = yw - Xw @ beta
    dof = len(y) - X.shape[1]
    s2 = res @ res / dof
    cov = s2 * np.linalg.inv(Xw.T @ Xw)
    ybar = np.sum(w * y) / np.sum(w)
    r2 = 1 - np.sum(w * (y - X @ beta) ** 2) / np.sum(w * (y - ybar) ** 2)
    return beta, np.sqrt(np.diag(cov)), dof, r2


for sp in ("plaice", "LRD", "dab"):
    c = np.array([float(r[f"cond_{sp}"]) if r[f"cond_{sp}"] not in ("", "nan") else np.nan for r in rows])
    n = np.array([float(r[f"n_{sp}"]) if r[f"n_{sp}"] not in ("", "nan") else 0 for r in rows])
    ok = np.isfinite(c) & (n >= 5)
    print(f"\n== {sp}: stations with >= 5 fish {ok.sum()}, fish {int(n[ok].sum())}")
    for name, d in (("ln B", np.log(B)), ("ln P", np.log(P)), ("ln B/P", np.log(B / P)), ("swept", S)):
        X = np.column_stack([np.ones(ok.sum()), d[ok]])
        b, se, dof, r2 = wls(X, c[ok], n[ok])
        t = T975.get(dof, 2.0)
        print(f"  cond ~ {name:7s}: slope {b[1]:+.4f} (95 % CI {b[1]-t*se[1]:+.4f} .. {b[1]+t*se[1]:+.4f}), R2 {r2:.2f}")
    X = np.column_stack([np.ones(ok.sum()), np.log(B)[ok], np.log(P)[ok]])
    b, se, dof, r2 = wls(X, c[ok], n[ok])
    t = T975.get(dof, 2.0)
    print(f"  cond ~ ln B + ln P: B {b[1]:+.4f} (+-{t*se[1]:.4f}), P {b[2]:+.4f} (+-{t*se[2]:.4f}), R2 {r2:.2f}")

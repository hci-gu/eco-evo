"""Main per-predator table (markdown) from G_summary.csv (run cap10) + t_cap from the E output.
Run: python3 -I scripts/H_table.py tables/G_summary.csv tables/E_fit_meals_cap10.txt > tables/H_main_table.md
"""
import re
import sys
import numpy as np
import pandas as pd


def main(csv, eout):
    d = pd.read_csv(csv)
    d = d[d.run == "cap10"].copy()
    tc = {}; cont = []
    for ln in open(eout):
        m = re.search(r"(\S+ \S+ Q\d(?: L\S+)?): n .* median t_cap (\d+) h", ln)
        if m:
            tc[m.group(1)] = float(m.group(2))
        m = re.match(r"^CONT\s+\S+\s+\d\s+(\S+)", ln)
        if m:
            cont.append(float(m.group(1)))
    d["dAIC_CONT"] = cont[:len(d)]
    cap = 10.0
    print("| stratum | n (hauls) | empty obs | best model | dAIC CONT (vs best) | dAIC CONT0 / DAILY (vs PULSED2) | G/df PULSED2 / CONT0 | "
          "lambda meals/d [90%] | mean gap d | meal % BW [90%] | t_empty of meal h | fasting share pi | overlap | "
          "P0 model | I/Cmax | wait share (log) [90%] | haul CV |")
    print("|" + "---|" * 16)
    for _, r in d.iterrows():
        t = tc.get(r.stratum, np.nan)
        te = t * np.sqrt(r.meal_bw / cap)
        icm = "-" if pd.isna(r.I_cmax) else f"{r.I_cmax:.2f}"
        print(f"| {r.stratum} | {int(r.n)} ({int(r.hauls)}) | {r.P0_obs:.2f} | {r.best_model} | {r.dAIC_CONT:+.0f} | "
              f"{r.dAIC_CONT0:+.0f} / {r.dAIC_DAILY:+.0f} | {r.G_df_P2:.1f} / {r.G_df_C0:.1f} | "
              f"{r.lam_d:.1f} [{r.lam_d_lo:.1f}-{r.lam_d_hi:.1f}] | {r.gap_d:.2f} | {r.meal_bw:.2f} [{r.meal_lo:.2f}-{r.meal_hi:.2f}] | "
              f"{te:.0f} | {r.pi:.2f} [{r.pi_lo:.2f}-{r.pi_hi:.2f}] | {r.overlap:.1f} | {r.P0_true:.2f} | {icm} | "
              f"{r.wait_log:.2f} [{r.wl_lo:.2f}-{r.wl_hi:.2f}] | {r.cv_haul:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

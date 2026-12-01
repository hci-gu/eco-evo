"""Collect the SUMMARY blocks of E_fit_meals outputs into one CSV and print key columns.
Run: python3 -I scripts/G_collect.py tables/E_fit_meals_cap10.txt tables/E_fit_meals_sens_*.txt > tables/G_collect_stdout.txt
Writes tables/G_summary.csv next to the first input.
"""
import os
import re
import sys
import pandas as pd


def parse(path):
    lines = open(path).read().splitlines()
    i = lines.index("SUMMARY")
    head = lines[i + 1].split()
    rows = []
    for ln in lines[i + 2:]:
        m = re.match(r"^\s*(.+?Q\d(?: L\S+)?)\s+(\d.*)$", ln)
        if not m:
            continue
        vals = m.group(2).split()
        rows.append([m.group(1)] + vals)
    df = pd.DataFrame(rows, columns=head)
    for c in head[1:]:
        if c != "best_model":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df.insert(0, "run", os.path.basename(path).replace("E_fit_meals_", "").replace(".txt", ""))
    return df


def main(paths):
    d = pd.concat([parse(p) for p in paths], ignore_index=True)
    d.to_csv(os.path.join(os.path.dirname(paths[0]), "G_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["run", "stratum", "P0_obs", "best_model", "dAIC_CONT0", "dAIC_DAILY", "G_df_P2", "G_df_C0", "pi", "lam_d",
            "lam_d_lo", "lam_d_hi", "gap_d", "meal_bw", "meal_lo", "meal_hi", "I_cmax", "P0_true", "overlap",
            "wait_log", "wl_lo", "wl_hi", "cv_haul"]
    for r, g in d.groupby("run", sort=False):
        print(f"\n== {r}")
        print(g[cols[1:]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])

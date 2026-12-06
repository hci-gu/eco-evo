"""Monthly tables of room_cap.py, ration_parts.py and zoo_access.py from their JSON (calendar from start_doy).

Usage: python3 summarise_runs.py RUNS_DIR
"""
import json, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])


def months(rec):
    n = len(rec['days'])
    doy = (rec['start_doy'] - 1 + np.arange(n)) % 365
    return np.minimum((doy / (365 / 12)).astype(int), 11), np.arange(n) // 365


rc = json.load(open(d / 'room_cap_u134_2y.json'))
mon, yr = months(rc)
print('room_cap: share of the demand energy the reserve room cut; B share in capped cells; fill; s_T (years 1-2)')
for m in range(12):
    row = []
    for y in (0, 1):
        s = [x for x, mm, yy in zip(rc['days'], mon, yr) if mm == m and yy == y]
        cut = 1 - sum(x['e_out'] for x in s) / sum(x['e_in'] for x in s)
        row.append(f"{cut:.3f} {np.mean([x['capped_share'] for x in s]):.3f} {np.mean([x['fill'] for x in s]):.3f}"
                   f" {np.mean([x['sT'] for x in s]):.3f}")
    print(f'  {m + 1:2d}  ' + '   |   '.join(row))
for y in (0, 1):
    s = [x for x, yy in zip(rc['days'], yr) if yy == y]
    print(f'  year {y + 1}: cut {1 - sum(x["e_out"] for x in s) / sum(x["e_in"] for x in s):.3f}, '
          f'fill {np.mean([x["fill"] for x in s]):.3f}')

rp = json.load(open(d / 'ration_parts_u134_2y.json'))
mon, yr = months(rp)
print(f"\nration_parts (t/t/yr; menu {rp['menu']}): R  Ppos  Puni  T  R/Ppos  Ppos/Puni  R by prey")
for y in (0, 1):
    print(f'year {y + 1}')
    for m in list(range(12)) + [None]:
        s = [x for x, mm, yy in zip(rp['days'], mon, yr) if yy == y and (m is None or mm == m)]
        R, Pp, Pu, T = (np.mean([x[k] for x in s]) for k in ('R', 'Ppos', 'Puni', 'T'))
        Rj = np.mean([x['Rj'] for x in s], axis=0)
        print(f'  {"year" if m is None else m + 1:>4}  {R:5.2f} {Pp:5.2f} {Pu:5.2f}  {T:.3f}  {R / Pp:.3f}  {Pp / Pu:.3f}'
              f'   {" ".join(f"{v:.2f}" for v in Rj)}')

za = json.load(open(d / 'zoo_access_u134_1y.json'))
mon, yr = months(za)
print('\nzoo_access (year 1): zooplankton t/cell, visible to the planktivores, visible share, a per tick, q10')
for m in range(12):
    s = [x for x, mm in zip(za['days'], mon) if mm == m]
    g = {k: np.mean([x[k] for x in s]) for k in s[0]}
    print(f"  {m + 1:2d}  {g['Z']:6.2f}  {g['Zvis']:6.2f}  {g['Zvis'] / g['Z']:.3f}  {g['a']:.3e}  {g['q']:.2f}")

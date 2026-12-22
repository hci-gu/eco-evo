"""Per-year table and the criterion verdict (../closure/CRITERION.md) for stage_budget_inf.py runs.

Usage: python3 closure_evaluate.py RUN.json [RUN.json ...]
"""
import json, sys
import numpy as np

P = 0.66
SHOW = ('benthivorous_fish', 'whiting', 'predatory_fish', 'mackerel', 'porpoises', 'seals', 'zooplankton', 'krill',
        'mobile_epifauna')
for path in sys.argv[1:]:
    days = json.load(open(path))['days']
    years = len(days) // 365
    print(f'\n=== {path.split("/")[-1]} ({years} years) ===')
    print('year  B/design  J/B    fill  growth/P  M2 on J  M2 on A  starv   window t/yr  recruits  | '
          + ' '.join(f'{f[:9]:>9s}' for f in SHOW))
    ratio, jb = [], []
    first = days[0].get('allB')
    for y in range(years):
        D = days[y * 365:(y + 1) * 365]
        J = np.mean([d['J'] for d in D]); A = np.mean([d['A'] for d in D]); B = J + A
        r = float(np.mean([(d['J'] + d['A']) / d['design'] for d in D])); ratio.append(r); jb.append(J / B)
        mj = sum(v[0] for d in D for v in d['pred'].values()) / J
        ma = sum(v[1] for d in D for v in d['pred'].values()) / A
        win = sum(d['flows'].get('j_window', [0, 0])[0] for d in D)
        bk = D[0].get('books')
        grow = sum(d['books']['gain_growth'] for d in D) / B / P if bk else float('nan')
        starv = sum(d['books']['loss_starvation'] for d in D) / B if bk else float('nan')
        recr = sum(d['books']['gain_recruit'] for d in D) if bk else float('nan')
        tot = (' '.join(f'{np.mean([d["allB"][f] for d in D]) / first[f]:9.2f}' for f in SHOW) if first else '')
        print(f'{y + 1:4d}  {r:8.3f}  {J / B:5.3f}  {np.mean([d["fill"] for d in D]):4.2f}  {grow:8.2f}  {mj:7.3f}  '
              f'{ma:7.3f}  {starv:5.3f}  {win:11.0f}  {recr:8.0f}  | {tot}')
    if years >= 10:
        ok1 = all(0.90 <= x <= 1.10 for x in ratio[2:10])
        ok2 = all(0.35 <= x <= 0.48 for x in jb[2:10])
        slope = float(np.exp(np.polyfit(np.arange(5), np.log(ratio[5:10]), 1)[0]) - 1.0)
        ok3 = abs(slope) <= 0.01
        print(f'criterion: (1) B/design 0.90-1.10 in years 3-10: {"yes" if ok1 else "NO"} '
              f'({min(ratio[2:10]):.2f}-{max(ratio[2:10]):.2f}); (2) J/B 0.35-0.48: {"yes" if ok2 else "NO"} '
              f'({min(jb[2:10]):.2f}-{max(jb[2:10]):.2f}); (3) trend years 6-10 {100 * slope:+.2f} %/yr: '
              f'{"yes" if ok3 else "NO"} -> {"HOLDS THE LEVEL" if ok1 and ok2 and ok3 else "does not hold"}')
    # Year of the last complete year: predation on J per predator
    D = days[(years - 1) * 365:years * 365]
    J = np.mean([d['J'] for d in D]); A = np.mean([d['A'] for d in D])
    print(f'  year {years} predation per predator (/yr per t J, per t A): '
          + '; '.join(f'{p[:9]} {sum(d["pred"].get(p, [0, 0])[0] for d in D) / J:.3f} / '
                      f'{sum(d["pred"].get(p, [0, 0])[1] for d in D) / A:.3f}'
                      for p in sorted({p for d in D for p in d['pred']})))
    keys = sorted({k for d in D for k in d['flows']})
    print(f'  year {years} flows /yr per t J (per t A): '
          + '; '.join(f'{k} {sum(d["flows"].get(k, [0, 0])[0] for d in D) / J:+.3f} '
                      f'({sum(d["flows"].get(k, [0, 0])[1] for d in D) / A:+.3f})' for k in keys))

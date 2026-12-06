"""Monthly table of fill_budget.py's output: fill, set point, quantiles, each term's effect on the fill
(per month, summed over its days) and the energy flows per tonne (MJ/t/yr). Months by calendar (start_doy).

Usage: python3 summarise_fill.py FILL_JSON [FIELD_FILL_ROW]
"""
import json, sys
import numpy as np
d = json.load(open(sys.argv[1])); days = d['days']; doy0 = d['start_doy']
field = [float(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
# 'movement' is the energy step's net change of the fill (intake + costs + growth + gametes): the step only
# returns a settlement and apply_movement writes it, so that row repeats the split before it. Not summed twice.
TERMS = ['intake', 'costs', 'growth', 'gametes', 'movement', 'predation (eaten)', 'migration', 'stage exchange',
         'population (M1, starvation)', 'currents', 'impacts', 'extinction']
short = ['intake', 'cost', 'grow', 'gamet', '=net', 'eaten', 'migr', 'stage', 'pop', 'curr', 'imp', 'ext']
cum = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
def month(day):
    return int(np.searchsorted(cum, ((doy0 - 1 + day) % 365), side='right') - 1)
for y in range(len(days) // 365):
    D = days[y * 365:(y + 1) * 365]
    print(f'year {y + 1}: per month, the fill and each term\'s change of the fill (sum over the month)')
    print(' m  fill field  sT   q10  q50  q90 | ' + ' '.join(f'{s:>6s}' for s in short[:10]))
    tot = {k: 0.0 for k in TERMS}
    for m in range(12):
        M = [x for x in D if month(x['day']) == m]
        if not M:
            continue
        f = np.mean([x['fill'] for x in M]); sT = np.mean([x['sT'] for x in M])
        q = np.mean([x['q'] for x in M], axis=0)
        ds = {k: sum(x['terms'].get(k, [0, 0, 0])[0] for x in M) for k in TERMS}
        for k in TERMS:
            tot[k] += ds[k]
        fd = f'{field[m]:5.2f}' if field else '     '
        print(f'{m + 1:2d} {f:5.2f} {fd} {sT:5.2f} {q[0]:4.2f} {q[1]:4.2f} {q[2]:4.2f} | '
              + ' '.join(f'{ds[k]:+6.3f}' for k in TERMS[:10]))
    print('yr ' + ' ' * 34 + '| ' + ' '.join(f'{tot[k]:+6.2f}' for k in TERMS[:10]))
    print('   energy per tonne (MJ/t/yr; R flows / mean B): ' + ', '.join(
        f"{k} {sum(x['terms'].get(k, [0, 0, 0])[1] for x in D) / np.mean([x['B'] for x in D]):.0f}"
        for k in ('intake', 'costs', 'growth', 'gametes', '_nominal_cost')))
    print('   growth tonnes per tonne per yr: %.3f' % (sum(x['terms'].get('growth', [0, 0, 0])[2] for x in D)
                                                   / np.mean([x['B'] for x in D])))
    print('   energy per tonne by month (MJ/t/yr): intake / costs / growth')
    for m in range(12):
        M = [x for x in D if month(x['day']) == m]
        if not M:
            continue
        Bm = np.mean([x['B'] for x in M]); sc = 365.0 / len(M)
        e = [sum(x['terms'].get(k, [0, 0, 0])[1] for x in M) * sc / Bm for k in ('intake', 'costs', 'growth')]
        print(f'     {m + 1:2d} ' + ' '.join(f'{v:7.0f}' for v in e))

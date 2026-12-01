"""Model side of the per-group encounter rate (B2 step, 2026-12-01).

Runs tools/probes/budget_gate.py unchanged with lib.diagnostics.field_diet.potential_ration wrapped, and records
for every fish group, month and prey the raw encounter lambda_j = a_j(c) B_vis,j(c) averaged over the group's field
bed-depth spread (budget_gate section 298: the month's light multiplier, ingestion q10, krill layout and season,
the prey at their field-spread START densities), in t prey per t predator per day, plus h_j (ticks t / t).
No handling denominator: this is what the predator meets while searching the whole tick.
Writes ../tables/model_encounter.json.  Usage: python3 model_encounter.py  (from the repository root on sys.path)
"""
import inspect, json, os, runpy, sys
import numpy as np
REPO = '/home/simon/eco-evo'
sys.path.insert(0, REPO); os.chdir(REPO)
import lib.diagnostics.field_diet as fd

orig = fd.potential_ration
REC = {}


def wrapped(attack, handling, prey, weights, **kw):
    fr = inspect.currentframe().f_back
    loc = fr.f_locals
    pid, rows = loc.get('pid'), loc.get('rows')
    ticks = loc.get('ticks')
    tpy = kw.get('ticks_per_year', 1460)
    out = orig(attack, handling, prey, weights, **kw)
    if pid is not None and rows is not None:
        w = np.asarray(weights, float).ravel()
        lam = np.asarray(attack, float) * np.asarray(prey, float)
        t3 = kw.get('type3')
        if t3 is not None:
            lam = np.where(np.asarray(t3, bool)[:, None], lam * np.asarray(prey, float), lam)
        per = (lam * w).sum(axis=1) * tpy / 365.0  # t/t/day
        month = None if ticks is None else int(round((int(ticks[0]) / (tpy / 365.0) - 15.0) / 30.4))
        REC.setdefault(pid, {})[str(month)] = {
            'prey': [r[0] for r in rows], 'lam_per_day': per.tolist(),
            'h': [float(np.mean(r[2])) for r in rows], 'potential_per_day': out[0] / 365.0,
            'ticks_per_day': tpy / 365.0}
    return out


fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
import contextlib, io
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path(os.path.join(REPO, 'tools/probes/budget_gate.py'), run_name='__main__')
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tables', 'model_encounter.json')
json.dump(REC, open(out, 'w'), indent=1)
for pid, months in REC.items():
    tot = [sum(v['lam_per_day']) for k, v in sorted(months.items(), key=lambda kv: int(kv[0]))]
    print(f"{pid:20s} encounter t/t/d by month: " + ' '.join(f'{x:.3f}' for x in tot))
    m0 = months['0']
    print('   Jan per prey: ' + ', '.join(f"{p} {l:.4f} (h {h:.0f})" for p, l, h in zip(m0['prey'], m0['lam_per_day'], m0['h'])))

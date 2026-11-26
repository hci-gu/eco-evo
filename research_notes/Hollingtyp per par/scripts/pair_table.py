"""Per-pair sizing of the Holling type question (research note "Hollingtyp per par").

Policy-free, library as it stands. Each decision maker (zooplankton excluded:
its pairs scale with the mixed layer) stands at its field bed-depth spread
where one exists (GOV shares; benthivore adults), else on equal cells; prey at
the budget_gate field-spread densities (krill at the month's layout and
season). T = 1, every prey attacked (p = 1), shared handling, the month's
light and q10, interference at the predator's field density (as
budget_gate section 298). Per pair and month, per cell:

  X_j = h_j lambda_j, D = 1 + sum_k X_k + w B_pred
  share_j   = X_j / D        (share of the tick spent handling prey j)
  diet_j    = flow share of j in the predator's intake
  e_II      = -X_j / D       (elasticity of j's per-capita mortality to B_j, Type II)
  e_III     = 1 - 2 X_j / D  (same under Type III with a_III = a_II / B_j(c))
  r_II(0.1) = m(0.1 B_j) / m(B_j) under Type II, others fixed
  r_III(0.1)= the same under Type III calibrated to equal intake at B_j(c)

Cell values are weighted by the pair's flow (a prey's mortality is what the
predator's tonnes do to it); months are averaged. Run from the repo root:
    python3 "research_notes/Hollingtyp per par/scripts/pair_table.py"
"""
import contextlib
import io
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools', 'probes'))
os.chdir(ROOT)
with contextlib.redirect_stdout(io.StringIO()):
    import budget_gate as bg  # noqa: E402

from lib.diagnostics.field_diet import (FIELD_BED_SHARES, FIELD_STAGE_BED_SHARES,  # noqa: E402
                                        field_cell_weights)

env = bg.env
C = bg._C


def pair_inputs(i, ticks):
    q = 1.0
    if ticks is not None and getattr(env, '_has_ingestion_temperature', False):
        q = float(env.ingestion_temp_table[ticks, i].mean())
    rows = []
    for j in range(env.N_all):
        if not env.eat_static_mask[i, j]:
            continue
        prey_id = env.global_fg_order[j]
        months = (getattr(env, 'open_target_months', {}) or {}).get(prey_id)
        if prey_id not in bg.density and months is None:
            continue
        a = float(env.max_intake_mat[i, j]) * q
        if ticks is not None:
            a *= float(env.light_mult_table[ticks, i, j].mean())
        mult = (np.asarray(env.pair_depth_mult[i, j], dtype=np.float64).ravel()
                if getattr(env, '_has_pair_depth', False) else np.ones(C))
        h = float(env.handling_time_mat[i, j]) / q
        if ticks is not None and getattr(env, '_has_prey_energy', False):
            h *= float(env.prey_energy_table[ticks, j].mean())
        if months is not None and ticks is not None:
            mw = env.open_month_weights[ticks].mean(axis=0)
            dens = (mw[:, None, None] * np.asarray(months, dtype=np.float64)).sum(axis=0)
            season = (getattr(env, 'open_season', {}) or {}).get(prey_id)
            if season is not None:
                dens = dens * float(np.asarray(season)[ticks].mean())
            bv = dens.ravel() * bg._visible_share(i, j, prey_id)
        else:
            bv = (bg.density[prey_id] * bg._field_prey_cells(i, j, prey_id)).ravel()
        t3 = float(env._type3_pred_mask[i, j, 0, 0]) > 0.0
        rows.append((prey_id, a * mult, h, bv, t3))
    return rows


def table(i, pid):
    if pid in FIELD_BED_SHARES:
        shares, label = FIELD_BED_SHARES[pid]
    elif pid in FIELD_STAGE_BED_SHARES:
        shares, label = FIELD_STAGE_BED_SHARES[pid]
    else:
        shares, label = None, 'equal cells'
    wts = (field_cell_weights(bg._depth, shares) if shares is not None
           else np.full(bg._depth.shape, 1.0 / bg._depth.size)).ravel()
    w_int = (float(np.asarray(env.dm_interference)[i].ravel()[0])
             if getattr(env, '_has_interference', False) else 0.0)
    own = bg.density.get(pid, 0.0) * wts * C
    acc = {}
    sats = []
    for day in bg._months:
        rows = pair_inputs(i, bg._month_ticks(day))
        lam = np.array([r[1] * r[3] * (r[3] if r[4] else 1.0) for r in rows])
        h = np.array([r[2] for r in rows])[:, None]
        X = h * lam
        D = 1.0 + X.sum(axis=0) + w_int * own
        flow = lam / D * wts  # per tonne predator, weighted by where it stands
        tot = flow.sum()
        sats.append(float((wts * X.sum(axis=0) / D).sum()))
        for k, r in enumerate(rows):
            fw = flow[k] / max(flow[k].sum(), 1e-300)
            s = X[k] / D
            rest = D - X[k]
            # Type II (others fixed): m ~ a/(D); at 0.1 B_j: X_j -> 0.1 X_j
            if r[4]:
                x2 = X[k] / np.maximum(r[3], 1e-300) * 1.0  # not used for a Type III pair
            r_ii = D / (rest + 0.1 * X[k])
            r_iii = 0.1 * D / (rest + 0.01 * X[k])
            d = acc.setdefault(r[0], dict(share=[], diet=[], e2=[], e3=[], r2=[], r3=[], t3=r[4]))
            d['share'].append(float((wts * s).sum()))
            d['diet'].append(float(flow[k].sum() / tot) if tot > 0 else 0.0)
            d['e2'].append(float((fw * -s).sum()))
            d['e3'].append(float((fw * (1.0 - 2.0 * s)).sum()))
            d['r2'].append(float((fw * r_ii).sum()))
            d['r3'].append(float((fw * r_iii).sum()))
    print(f"\n{pid} ({label}); interference w {w_int:g}; mean ceiling share S/D {np.mean(sats):.2f}")
    print(f"  {'prey':26s} {'type':4s} {'diet':>5s} {'X/D':>5s} {'e_II':>6s} {'e_III':>6s} {'m(0.1)/m: II':>13s} {'III':>6s}")
    for prey, d in sorted(acc.items(), key=lambda kv: -np.mean(kv[1]['diet'])):
        print(f"  {prey:26s} {'III' if d['t3'] else 'II':4s} {np.mean(d['diet']):5.2f} {np.mean(d['share']):5.2f}"
              f" {np.mean(d['e2']):+6.2f} {np.mean(d['e3']):+6.2f} {np.mean(d['r2']):13.2f} {np.mean(d['r3']):6.2f}")


for i, pid in enumerate(env.dm_ids):
    if pid == 'zooplankton':
        continue
    if not any(env.eat_static_mask[i]):
        continue
    table(i, pid)


# ---------------------------------------------------------------------------
# Prey side: each prey's per-capita predation mortality elasticity to its own
# density, summed over its predators weighted by the booked M2 (library
# predation_mortality), under today's types and with every pair Type III.
# A prey whose total is near 0 is not exposed to depensation whatever the type.
# ---------------------------------------------------------------------------
print("\n=== prey side: booked-M2-weighted elasticity of per-capita predation mortality ===")
ELAST = {}
for i, pid in enumerate(env.dm_ids):
    if pid == 'zooplankton' or not any(env.eat_static_mask[i]):
        continue
    if pid in FIELD_BED_SHARES:
        shares = FIELD_BED_SHARES[pid][0]
    elif pid in FIELD_STAGE_BED_SHARES:
        shares = FIELD_STAGE_BED_SHARES[pid][0]
    else:
        shares = None
    wts = (field_cell_weights(bg._depth, shares) if shares is not None
           else np.full(bg._depth.shape, 1.0 / bg._depth.size)).ravel()
    w_int = (float(np.asarray(env.dm_interference)[i].ravel()[0])
             if getattr(env, '_has_interference', False) else 0.0)
    own = bg.density.get(pid, 0.0) * wts * C
    e2, e3 = {}, {}
    for day in bg._months:
        rows = pair_inputs(i, bg._month_ticks(day))
        lam = np.array([r[1] * r[3] * (r[3] if r[4] else 1.0) for r in rows])
        X = np.array([r[2] for r in rows])[:, None] * lam
        D = 1.0 + X.sum(axis=0) + w_int * own
        for k, r in enumerate(rows):
            fw = lam[k] / D * wts
            fw = fw / max(fw.sum(), 1e-300)
            e2.setdefault(r[0], []).append(float((fw * -(X[k] / D)).sum()) if not r[4]
                                           else float((fw * (1 - 2 * X[k] / D)).sum()))
            e3.setdefault(r[0], []).append(float((fw * (1 - 2 * X[k] / D)).sum()))
    for prey in e2:
        ELAST[(pid, prey)] = (np.mean(e2[prey]), np.mean(e3[prey]))
for prey, preds in sorted(bg.booked_m2.items()):
    tot = sum(m for p, m in preds.items() if (p, prey) in ELAST)
    if tot <= 0:
        continue
    now = sum(m * ELAST[(p, prey)][0] for p, m in preds.items() if (p, prey) in ELAST) / tot
    all3 = sum(m * ELAST[(p, prey)][1] for p, m in preds.items() if (p, prey) in ELAST) / tot
    parts = ", ".join(f"{p} {m / tot:.2f}" for p, m in sorted(preds.items(), key=lambda kv: -kv[1])
                      if (p, prey) in ELAST)
    print(f"  {prey:24s} booked M2 {tot:7.3f} /yr  elasticity today {now:+.2f}, all III {all3:+.2f}   ({parts})")

"""The water column's POTENTIAL ration by bed-depth class, policy-free (2026-12-04, user: "Rakna vattenpelarens
ranson pa djupet policyfritt"). Does the deep water column starve because its prey is not at depth in the run
(placement), because there is too little of it (level), or because the library's a at depth cannot pay even with
the field prey there?

Frozen checkpoint on the tensor engine, wc_placement.py's set-up (60x60, seed 123, fished, currents as given).
Before each day the prey state is snapshot and, for each of the day's ticks, the water column's potential intake
per tonne is computed in every cell with the engine's own algebra (section 242 shared handling, as
field_diet.potential_ration / budget_gate's section 298 block): every menu prey attacked (fixed attack, p = 1), the
whole tick foraging (T = 1), the tick's daylight multiplier per pair, the pair depth tables, ingestion q10 (on a and
1/h), the prey's energy season on h, interference w x the water column's own density; visible prey = pair access x
stage access (f_J J + f_A (B - J)), no hiding (every fish floor against the water column is 1.0). Three prey arms
through the same function:
  A run      the run's prey per cell as they stand that day;
  B layout   each prey's run total that day laid out on its FIELD shape (field_prey_shape / field_stage_shapes;
             krill on its month layout): only where the prey stand changes;
  C field    the prey at their DESIGNED month densities (field_diet.design_density) on the field shapes: budget_gate's
             section 298 set-up per class. Rule 348 calibrated this water column's a so that C at the field WC spread
             equals the field ration, 78 % of it over 150-250 m beds: C at 150-250 m is near the target by
             construction; the informative numbers are A/B (placement), B/C (level) and realised/A.
The predator's own density for interference: A the run's per cell; B the run's WC total on the WC field shape;
C the design density on that shape. "Potential" ignores the reserve-room cap, the harvest cap and the per-pair
demand <= visible bound: an upper bound on intake, not a forecast.
Also accumulated in the run: the realised intake (predation `actual`, tonnes) and assimilated gain by cell.
Per year and bed class: potential t/t/yr per arm (equal cells within the class, and A also weighted by the water
column's biomass), assimilated MJ/t/yr, realised ration and realised / potential A, and the per-prey split at
150-250 m. Diagnostic only; nothing is set from it.
Usage (repo root): python3 ".../wc_deep_ration.py" CKPT [--years 3] [--library LIB] [--currents on] [--json F]"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo')

ap = argparse.ArgumentParser()
ap.add_argument('checkpoints')
ap.add_argument('--project', default='mareld2.yaml')
ap.add_argument('--grid', default='60x60')
ap.add_argument('--years', type=int, default=3)
ap.add_argument('--seed', type=int, default=123)
ap.add_argument('--impact-scale', action='append', default=[])
ap.add_argument('--device', default='auto')
ap.add_argument('--library', default=None)
ap.add_argument('--group', default='predatory_fish')
ap.add_argument('--potential-library', default=None,
                help='take the pair tables of the potential from this library (the run keeps --library)')
ap.add_argument('--json', default=None)
from lib.environments.ecosystem_env.currents import add_current_arguments, current_options
add_current_arguments(ap)
args = ap.parse_args()

import torch, yaml, inference
from lib.gpu import ecosystem as _eco, orientation
from lib.gpu.ecosystem import TensorEcosystem
from lib.gpu.inference import build_runner
from lib.runners.warmup import settle, warmup_ticks
from lib.world.tick_time import LIBRARY_TICK_HOURS
from lib.world import habitat
from lib.diagnostics.field_diet import (bed_class, field_prey_shape, field_stage_shapes, field_cell_weights,
                                        FIELD_BED_SHARES, FIELD_QB, design_density)
from tools.probes.wall_probe import parse_scales

H, W = (int(x) for x in args.grid.lower().replace('x', '*').split('*'))
C = H * W
th = LIBRARY_TICK_HOURS

# --- realised intake and gain of the water column per cell (in place: replayed by the CUDA graph) ---
ACC = {}
_orig_pred = _eco.TensorEcosystem.predation
def _pred(self, *a, **kw):
    out = _orig_pred(self, *a, **kw)
    if ACC:
        d = ACC['d']
        ACC['eat'] += out[4][0, d].double()       # [G, C] tonnes eaten per prey
        ACC['gain'] += out[2][0, d].double()      # [C] assimilated MJ
    return out
_eco.TensorEcosystem.predation = _pred

env = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False, apply_natural_mortality=True,
                          migration=True, mass_balance=True, tick_hours=th, currents=current_options(args),
                          library_path=args.library)
policies, mean, var = inference.load_policies_and_stats(env, args.checkpoints, verbose=False)
base = {i: np.array(env.grid.get_map(i), copy=True) for i in inference._load_inference_map_paths(args.project)
        if env.grid.get_map(i) is not None}
scales = parse_scales(args.impact_scale)
inference.apply_impact_scales(env, base, scales)
warm = inference.run_warmup_days(args.checkpoints)
probe = TensorEcosystem(env, args.device)
pol, m, v = orientation.transform_policies(policies, mean, var, probe, 0)
del probe

settle(env, warmup_ticks(warm, th), seed=args.seed, policies=pol, obs=(m, v), engine='gpu', device=args.device)
per_day = int(round(24 / th))
model, runner = build_runner(env, pol, m, v, args.years * 365 * per_day, device=args.device, diagnostics=True)
ids = list(model.ids)
G = len(ids)
gw = ids.index(args.group)
d = list(model.dm_positions).index(gw)
dev = runner.biomass.device
ACC.update(d=d, eat=torch.zeros((G, C), dtype=torch.float64, device=dev),
           gain=torch.zeros(C, dtype=torch.float64, device=dev))

# --- static pair tables of the water column's row (numpy, float64) ---
pm = model
if args.potential_library:
    env_p = inference.build_env(args.project, (H, W), seed=args.seed, verbose=False, apply_natural_mortality=True,
                                migration=True, mass_balance=True, tick_hours=th, currents=current_options(args),
                                library_path=args.potential_library)
    pm = TensorEcosystem(env_p, 'cpu')
    assert list(pm.ids) == ids and list(pm.dm_positions) == list(model.dm_positions)
def npf(t):
    return t.detach().double().cpu().numpy()

menu = np.array([bool(env.eat_static_mask[env.dm_ids.index(args.group), j]) for j in range(G)])
assert list(env.global_fg_order) == ids
P = np.flatnonzero(menu)
names = [ids[j] for j in P]
a0 = npf(pm.intake_rate)[0, d, P, 0]                          # (P,)
light = npf(pm.light_mult)[:, d, P, 0] if pm.light_pairs else None   # (period, P)
pdepth = npf(pm.pair_depth)[0, d][P] if pm.pair_depth is not None else np.ones((len(P), C))
h0 = npf(pm.handling)[0, d, P, 0]
penergy = npf(pm.prey_energy)[:, P] if pm.prey_energy is not None else None
eg0 = npf(pm.energy_gain)[0, d, P, 0]
type3 = npf(pm.type3)[0, d, P, 0] > 0
w_int = float(npf(pm.interference).reshape(len(pm.dm_positions), -1)[d, 0]) if pm.has_interference else 0.0
q10 = npf(pm.ingestion_temp)[:, d] if pm.ingestion_temp is not None else None
access = npf(pm.pair_access)[0, d, P, 0] if pm.pair_access is not None else np.ones(len(P))
fj = npf(pm.stage_f_j)[0, d, P, 0]
fa = npf(pm.stage_f_a)[0, d, P, 0]
staged = npf(pm.stage_mask)[0, P, 0] > 0
period = int(model.light_period)
ticks_per_year = 365 * per_day

# --- field shapes (mean 1 over the cells) and design densities ---
man = yaml.safe_load(open(args.project, encoding='utf-8-sig'))
depth = np.asarray(habitat.load_depth_map(man, args.project, (H, W)), dtype=float)
cls = bed_class(depth).ravel(); NC = 4
onehot = np.stack([(cls == k).astype(float) for k in range(NC)], axis=1)   # (C, NC)
ncell = onehot.sum(0)
meta = man['project_metadata']
area = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
start_density = {}
for entries in man.values():
    if isinstance(entries, list):
        for e in entries:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                start_density[e['group_id']] = float(e['inference_initial_biomass']) / area
shape_j, shape_a = {}, {}
for k, g in enumerate(P):
    pid = ids[g]
    st = field_stage_shapes(pid, env.fgs[pid], depth)
    if st is not None:
        shape_j[k], shape_a[k] = st[0].ravel(), st[1].ravel()
    else:
        s = field_prey_shape(pid, env.fgs[pid], depth).ravel()
        shape_j[k] = shape_a[k] = s
wc_shape = (field_cell_weights(depth, FIELD_BED_SHARES[args.group][0]) * depth.size).ravel()
krill_k = names.index('krill') if 'krill' in names else None
open_months = (getattr(env, 'open_target_months', {}) or {})
open_season = (getattr(env, 'open_season', {}) or {})
krill_months = np.asarray(open_months['krill'], dtype=float).reshape(12, C) if krill_k is not None else None
month_w = np.asarray(env.open_month_weights, dtype=float) if krill_months is not None else None
stage_start = np.asarray(env.stage_start, dtype=float)              # (period, G)


def month_of(li):
    return min(int((li % period) * th / 24.0 / (365.0 / 12.0)), 11)


def potential(vis, bwc, li):
    """Per-tick potential per tonne (P, C) and the assimilated MJ (C) at calendar index li."""
    a = a0[:, None] * pdepth
    if light is not None:
        a = a * light[li][:, None]
    h = h0.copy(); eg = eg0.copy()
    if penergy is not None:
        h = h * penergy[li]; eg = eg * penergy[li]
    q = float(q10[li]) if q10 is not None else 1.0
    lam = np.where(type3[:, None], a * vis * vis, a * vis)
    busy = (h[:, None] * lam).sum(0)
    rate = lam / (1.0 + busy + w_int * bwc)[None] * q
    return rate, (rate * eg[:, None]).sum(0)


def potential_daymean(vis, bwc, lis):
    """budget_gate's convention: a, h and q10 averaged over the ticks first (a check against the
    calibration; per tick is the engine's)."""
    a = a0[:, None] * pdepth
    if light is not None:
        a = a * light[lis].mean(0)[:, None]
    h = h0.copy(); eg = eg0.copy()
    if penergy is not None:
        h = h * penergy[lis].mean(0); eg = eg * penergy[lis].mean(0)
    q = float(q10[lis].mean()) if q10 is not None else 1.0
    a = a * q; h = h / q
    lam = np.where(type3[:, None], a * vis * vis, a * vis)
    busy = (h[:, None] * lam).sum(0)
    return lam / (1.0 + busy + w_int * bwc)[None]


def class_mean(x):
    return (x @ onehot) / ncell


years = []
for y in range(args.years):
    ACC['eat'].zero_(); ACC['gain'].zero_()
    pot = {k: np.zeros((len(P), C)) for k in ('A', 'B', 'C')}
    potCd = np.zeros((len(P), C)); nday = 0
    mj = {k: np.zeros(C) for k in ('A', 'B', 'C')}
    potA_w = np.zeros(C); potA_w_noint = np.zeros(C)
    wsum = np.zeros(C)
    n = 0
    prey_cls = np.zeros((len(P), NC)); prey_cls_field = np.zeros((len(P), NC))
    for day in range(365):
        b = npf(runner.biomass[0])                                    # (G, H, W)
        b = b.reshape(G, C)
        jv = np.minimum(np.clip(npf(runner.juvenile[0]).reshape(G, C), 0, None), b)
        tick0 = int(runner.tick.reshape(-1)[0]) if runner.tick.numel() else 0
        ls = int(runner.light_start.reshape(-1)[0])
        bw = b[gw]
        # run prey, visible to the water column
        vis_j = np.where(staged[:, None], fj[:, None] * jv[P], 0.0)
        vis_a = np.where(staged[:, None], fa[:, None] * (b[P] - jv[P]), b[P]) * access[:, None]
        vis_j = vis_j * access[:, None]
        visA = vis_j + vis_a
        tj, ta = vis_j.sum(1), vis_a.sum(1)
        bwc_B = bw.sum() * wc_shape / C
        for t in range(per_day):
            li = (ls + tick0 + t) % period
            mo = month_of(li)
            # B: run totals on the field shapes (krill on its month layout)
            visB = np.stack([(tj[k] * shape_j[k] + ta[k] * shape_a[k]) / C for k in range(len(P))])
            # C: design month densities on the field shapes
            visC = np.zeros_like(visA)
            for k, g in enumerate(P):
                pid = ids[g]
                if k == krill_k:
                    dens = (month_w[li] @ krill_months) * float(np.asarray(open_season['krill'])[li])
                    visC[k] = dens * access[k]
                    lay = month_w[li] @ krill_months
                    visB[k] = (tj[k] + ta[k]) * lay / lay.sum()
                    continue
                dd = design_density(env.fgs[pid].params, start_density.get(pid, 0.0), mo)
                if staged[k]:
                    js = float(stage_start[li, g])
                    visC[k] = dd * (js * fj[k] * shape_j[k] + (1 - js) * fa[k] * shape_a[k]) * access[k]
                else:
                    visC[k] = dd * shape_a[k] * access[k]
            bwc_C = design_density(env.fgs[args.group].params, start_density.get(args.group, 0.0), mo) * wc_shape
            for arm, vis, bwc in (('A', visA, bw), ('B', visB, bwc_B), ('C', visC, bwc_C)):
                r, e = potential(vis, bwc, li)
                pot[arm] += r; mj[arm] += e
            rA, _ = potential(visA, bw, li)
            potA_w += rA.sum(0) * bw
            rA0, _ = potential(visA, np.zeros(C), li)
            potA_w_noint += rA0.sum(0) * bw
            wsum += bw
            n += 1
        lis = np.array([(ls + tick0 + t) % period for t in range(per_day)])
        potCd += potential_daymean(visC, bwc_C, lis); nday += 1
        prey_cls += visA @ onehot; prey_cls_field += visC @ onehot
        runner.run(per_day)
    scale = ticks_per_year / n                         # per-tick means -> per year
    eat = ACC['eat'].cpu().numpy(); gain = ACC['gain'].cpu().numpy()
    wcls = wsum @ onehot                                # sum over ticks of WC tonnes per class
    row = dict(
        pot={k: (class_mean(v.sum(0)) * scale).tolist() for k, v in pot.items()},
        pot_by_prey={k: ((v @ onehot) / ncell * scale).tolist() for k, v in pot.items()},
        mj={k: (class_mean(v) * scale).tolist() for k, v in mj.items()},
        potA_wc=((potA_w @ onehot) / np.maximum(wcls, 1e-30) * ticks_per_year).tolist(),
        potA_wc_noint=((potA_w_noint @ onehot) / np.maximum(wcls, 1e-30) * ticks_per_year).tolist(),
        potC_daymean_by_prey=((potCd @ onehot) / ncell * ticks_per_year / nday).tolist(),
        realised=((eat[P].sum(0) @ onehot) / np.maximum(wcls, 1e-30) * ticks_per_year).tolist(),
        realised_mj=((gain @ onehot) / np.maximum(wcls, 1e-30) * ticks_per_year).tolist(),
        realised_total=float(eat[P].sum() / max(wsum.sum(), 1e-30) * ticks_per_year),
        wc_share=(wcls / wcls.sum()).tolist(),
        prey_vis_density_run=(prey_cls / (365 * ncell)).tolist(),
        prey_vis_density_field=(prey_cls_field / (365 * ncell)).tolist(),
    )
    years.append(row)
    print(f'year {y + 1} done', flush=True)

qb = FIELD_QB[args.group][0]
print(f'\nwc_deep_ration: {args.group} {args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} '
      f'library {args.library}' + (f'; potential tables from {args.potential_library}' if args.potential_library else ''))
print('classes < 100 / 100-150 / 150-250 / >= 250 m; cell share ' + ' '.join(f'{x / C:.3f}' for x in ncell)
      + f'; field Q/B {qb:.2f} t/t/yr; prey: ' + ', '.join(names))
print('potential = T 1, every prey attacked, no room / harvest cap (t prey / t WC / yr); equal cells in the class '
      'unless noted')
for i, r in enumerate(years):
    print(f'\nyear {i + 1}: WC share by class ' + ' '.join(f'{x:.3f}' for x in r['wc_share'])
          + f'; realised ration (all) {r["realised_total"]:.2f}')
    for arm, lab in (('A', 'A run prey     '), ('B', 'B field layout '), ('C', 'C field        ')):
        print(f'  potential {lab} ' + ' '.join(f'{x:6.2f}' for x in r['pot'][arm])
              + '   MJ ' + ' '.join(f'{x:7.0f}' for x in r['mj'][arm]))
    print('  potential A at the WC   ' + ' '.join(f'{x:6.2f}' for x in r['potA_wc'])
          + '   (w = 0: ' + ' '.join(f'{x:.2f}' for x in r['potA_wc_noint']) + ')')
    print('  realised ration         ' + ' '.join(f'{x:6.2f}' for x in r['realised'])
          + '   MJ ' + ' '.join(f'{x:7.0f}' for x in r['realised_mj']))
    print('  realised / pot A at WC  ' + ' '.join(f'{a / max(b, 1e-9):6.2f}' for a, b in zip(r['realised'], r['potA_wc'])))
    print('  A / B  (placement)      ' + ' '.join(f'{a / max(b, 1e-9):6.2f}' for a, b in zip(r['pot']['A'], r['pot']['B'])))
    print('  B / C  (level)          ' + ' '.join(f'{a / max(b, 1e-9):6.2f}' for a, b in zip(r['pot']['B'], r['pot']['C'])))
    fw = np.array(FIELD_BED_SHARES[args.group][0])
    pc = np.array(r['pot_by_prey']['C']); pcd = np.array(r['potC_daymean_by_prey'])
    print('  C at the field WC spread (shares ' + ' '.join(f'{x:.3f}' for x in fw) + '), per prey '
          + ', '.join(f'{nm} {x:.3f}' for nm, x in zip(names, pc @ fw)) + f'; total {(pc @ fw).sum():.2f}'
          + f'  | day-mean a (budget_gate convention) total {(pcd @ fw).sum():.2f}: '
          + ', '.join(f'{nm} {x:.3f}' for nm, x in zip(names, pcd @ fw)))
    print('  per prey at 150-250 m (t/t/yr)  A / B / C; visible density run / field (t/km2)')
    for k, nm in enumerate(names):
        print(f'    {nm:20s} ' + ' / '.join(f'{r["pot_by_prey"][arm][k][2]:.3f}' for arm in 'ABC')
              + f'   dens {r["prey_vis_density_run"][k][2]:.3f} / {r["prey_vis_density_field"][k][2]:.3f}')
if args.json:
    json.dump(dict(years=years, names=names, field_qb=qb), open(args.json, 'w'), indent=1)

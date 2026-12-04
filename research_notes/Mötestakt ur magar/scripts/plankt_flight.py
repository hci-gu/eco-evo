"""Do the planktivores flee the water column upslope? (2026-12-04, user: "Mät om planktivorerna flyr uppåt från
vattenpelaren".) Frozen checkpoint on the tensor engine, wc_placement.py's set-up, two arms:
  base   as trained;
  blind  the planktivores' observation is built from a state with the water column removed (its biomass and
         reserve 0, so its biomass, visible and energy channels and their encounter draws read 0, own cell and
         neighbours); every other observer and every flow unchanged. Applied in the warm-up too.
If the planktivores stand shallow to avoid the water column, blind moves them deeper (towards the field shape) and
raises the water column's intake over >= 150 m beds.
Daily: bed-class shares of planktivore J and adults and of the WC; the overlap X (mean planktivore density under a WC
tonne / box mean); the WC's per-class fill and the planktivore tonnes it ate by class (predation `actual`).
Usage (repo root): python3 ".../plankt_flight.py" CKPT [--blind] [--years 3] [--library LIB] [--currents on]"""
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
ap.add_argument('--blind', action='store_true')
ap.add_argument('--observer', default='planktivorous_fish')
ap.add_argument('--target', default='predatory_fish')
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
from lib.diagnostics.field_diet import bed_class, field_prey_shape, FIELD_BED_SHARES
from tools.probes.wall_probe import parse_scales

H, W = (int(x) for x in args.grid.lower().replace('x', '*').split('*'))
th = LIBRARY_TICK_HOURS

# --- blind arm: the observer's rows come from a state without the target ---
_orig_obs = _eco.TensorEcosystem.observations
def _obs(self, biomass, reserve, *a, **kw):
    out = _orig_obs(self, biomass, reserve, *a, **kw)
    if not args.blind:
        return out
    ids = list(self.ids)
    g = ids.index(args.target)
    d = list(self.dm_positions).index(ids.index(args.observer))
    b2 = biomass.clone(); r2 = reserve.clone()
    b2[:, g] = 0.0; r2[:, g] = 0.0
    out2 = _orig_obs(self, b2, r2, *a, **kw)
    out = out.clone()
    out[:, d] = out2[:, d]
    return out
_eco.TensorEcosystem.observations = _obs

# --- the WC's per-cell intake per prey (predation `actual`) ---
EAT = {}
_orig_pred = _eco.TensorEcosystem.predation
def _pred(self, *a, **kw):
    out = _orig_pred(self, *a, **kw)
    acc = EAT.get('acc')
    if acc is not None:
        acc += out[4][0, EAT['d']].double()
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
gw = ids.index(args.target); gp = ids.index(args.observer)
EAT['d'] = list(model.dm_positions).index(gw)
EAT['acc'] = torch.zeros((len(ids),) + tuple(runner.biomass[0, gw].shape), dtype=torch.float64,
                         device=runner.biomass.device)

man = yaml.safe_load(open(args.project, encoding='utf-8-sig'))
depth = np.asarray(habitat.load_depth_map(man, args.project, (H, W)), dtype=float)
cls = bed_class(depth).ravel(); NC = 4
me_w = float(env.fgs[args.target].max_energy_reserve)
field_p = field_prey_shape(args.observer, env.fgs[args.observer], depth).ravel()
field_p_sh = [float(field_p[cls == k].sum() / field_p.sum()) for k in range(NC)]
field_w_sh = list(FIELD_BED_SHARES[args.target][0])


def cs(x):
    return np.array([x[cls == k].sum() for k in range(NC)])


years = []
for y in range(args.years):
    sh = {k: np.zeros(NC) for k in ('wc', 'p_J', 'p_A')}
    wr = np.zeros(NC); wb = np.zeros(NC); num = 0.0; den = 0.0
    EAT['acc'].zero_()
    pb0 = float(runner.biomass[0, gp].double().sum())
    for day in range(365):
        runner.run(per_day)
        b = runner.biomass[0].double().flatten(1).cpu().numpy()
        r = runner.reserve[0, gw].double().flatten().cpu().numpy()
        jp = np.minimum(np.clip(runner.juvenile[0, gp].double().flatten().cpu().numpy(), 0, None), b[gp])
        wc, pl = b[gw], b[gp]
        sh['wc'] += cs(wc); sh['p_J'] += cs(jp); sh['p_A'] += cs(pl - jp)
        wb += cs(wc); wr += cs(r)
        if wc.sum() > 0 and pl.mean() > 0:
            num += (wc * pl).sum() / pl.mean(); den += wc.sum()
    eat = EAT['acc'].cpu().numpy().reshape(len(ids), -1)
    years.append(dict(shares={k: (v / v.sum()).tolist() for k, v in sh.items()},
                      overlap=num / den, wc_fill=(wr / np.maximum(wb * me_w, 1e-30)).tolist(),
                      wc_ate_plankt=cs(eat[gp]).tolist(), wc_ate_total=float(eat.sum()),
                      wc_mean_b=float(wb.sum() / 365), plankt_end_over_start=float(runner.biomass[0, gp].double().sum()) / pb0))
    print(f'year {y + 1} done', flush=True)

print(f'\nplankt_flight: {"BLIND" if args.blind else "base"} ({args.observer} blind to {args.target}: {args.blind}) '
      f'{args.checkpoints} {H}x{W} seed {args.seed} scales {scales or "none"} library {args.library}')
print('classes < 100 / 100-150 / 150-250 / >= 250 m; cell share ' + ' '.join(f'{(cls == k).mean():.3f}' for k in range(NC)))
for i, yr in enumerate(years):
    s = yr['shares']
    print(f'year {i + 1}:')
    print('  plankt adults ' + ' '.join(f'{x:.3f}' for x in s['p_A']) + '   field ' + ' '.join(f'{x:.2f}' for x in field_p_sh))
    print('  plankt J      ' + ' '.join(f'{x:.3f}' for x in s['p_J']))
    print('  water column  ' + ' '.join(f'{x:.3f}' for x in s['wc']) + '   field ' + ' '.join(f'{x:.2f}' for x in field_w_sh))
    print('  WC fill       ' + ' '.join(f'{x:.2f}' for x in yr['wc_fill']))
    a = np.array(yr['wc_ate_plankt'])
    print(f'  WC ate plankt {a.sum():.0f} t (' + ' '.join(f'{x / max(a.sum(), 1e-9):.2f}' for x in a)
          + f'); ration {yr["wc_ate_total"] / max(yr["wc_mean_b"], 1e-9):.2f} t/t/yr; overlap X plankt {yr["overlap"]:.2f};'
          f' plankt end/start {yr["plankt_end_over_start"]:.3f}')
if args.json:
    json.dump(dict(blind=args.blind, years=years, field_plankt=field_p_sh, field_wc=field_w_sh),
              open(args.json, 'w'), indent=1)

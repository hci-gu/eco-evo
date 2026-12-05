"""Bed prey K under the predators' FIELD placement (way A) and production by depth from the literature (way B).
2026-12-05, user: "Ja, räkna fram båda vägarna och visa först". Nothing is written to the library.

Target: today's start map of each bed prey, B*(c) = K(c)(1 - (F(c) + M2)/g) with the library K, the trawl map
UNMUTED (the field state the K tables were fitted to, 223.15) and M2 spread evenly (habitat.predation_m2).
Local M2: each booked pair's M2 spread over the cells by the predator's field shape s_p (GOV bed shares,
field_diet; the benthivores J/B 0.153 on the recruit shape, adults GOV; others uniform), flow-conserving at the
target: M2_p(c) = M2_p s_p(c) sum B*/sum(s_p B*).
Way A: K rows refitted by NNLS (as build_e1.py) so that K(c)(1 - (F + M2(c))/g) = target, total kept.
Way B: g(c) from the literature: (i) the members' r_max weighted by their depth structure (split_e1.py maps,
epifauna only), (ii) temperature at the bed (SHARK A16/A17 annual means by depth) with Cusson & Bourget 2005
(general model, +0.007 log10 P/B per C) or Q10 2 (Arrhenius upper bound); then B* at today's K and local M2
(no refit), and the K refit needed with that g(c).
Usage: python3 bed_production.py"""
import os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, yaml
from scipy.optimize import nnls
from lib.world import habitat
from lib.world.growth_budget import active_predation
from lib.world.impact_maps import load_impact_map_npz
from lib.diagnostics import field_diet
from lib.world.tick_time import LIBRARY_TICK_HOURS, ticks_per_year

TPY = ticks_per_year(LIBRARY_TICK_HOURS)
man = yaml.safe_load(open('mareld2.yaml', encoding='utf-8-sig')); lib = yaml.safe_load(open('fgconfig/fg_library.yaml'))
S, I = lib['species_definitions'], lib['interaction_definitions']
G = (60, 60)
depth = habitat.load_depth_map(man, 'mareld2.yaml', G)
maps = {'bottom_trawling': load_impact_map_npz('maps/fishing_bottom_otter_trawls.npz', 'bottom_trawling', 60, 60)}
active = [d['group_id'] for k in ('decision_makers', 'non_decision_makers') for d in man.get(k, [])
          if isinstance(d, dict) and not d.get('muted')]
cls = field_diet.bed_class(depth); NC = [int((cls == k).sum()) for k in range(4)]

def shape(pred):
    if pred == 'whiting':
        return field_diet.field_cell_weights(depth, field_diet.FIELD_BED_SHARES['whiting'][0]) * depth.size
    if pred == 'benthivorous_fish':
        ad = field_diet.field_cell_weights(depth, field_diet.FIELD_STAGE_BED_SHARES['benthivorous_fish'][0]) * depth.size
        rows = S[pred]['juvenile_stage']['recruit_depth_table']
        from lib.environments.ecosystem_env import open_pool
        juv = open_pool.depth_weight_map(open_pool._parse_rows(rows, 'weight', 'x'), depth, G); juv = juv / juv.mean()
        jb = float(np.mean(S[pred]['juvenile_stage']['start_share']))
        return jb * juv + (1 - jb) * ad
    return np.ones(G)

T_LEV = np.array([50, 75, 100, 125, 150, 200, 300.]); T_ANN = np.array([8.32, 7.83, 7.60, 7.44, 7.34, 7.24, 6.96])
Tbed = np.interp(depth, T_LEV, T_ANN)
dep = depth
members = {'crabs': (np.interp(dep, [100, 300], [0.9, 0.45]), 0.9),
           'pandalus': (np.select([dep < 200, dep < 300, dep < 500], [0.12, 0.57, 0.35], 0.0) / 0.40, 1.2),
           'small': (np.full(G, 0.5), 1.86)}
ROWS = {'mobile_epifauna': [81., 123., 173., 221., 272., 387.], 'norway_lobster': [81., 123., 173., 221., 272., 300.],
        'benthic_infauna': [100., 300.]}
BAND = ['<100', '100-150', '150-250', '>=250']

def bands(x, w=None):
    return [float(x[cls == k].mean()) if w is None else float((x * w)[cls == k].sum() / w[cls == k].sum()) for k in range(4)]

def fit(keep, rows, tgt):
    basis = np.stack([habitat.capacity_map((np.array(rows), np.eye(len(rows))[i]), depth).ravel() for i in range(len(rows))], 1)
    A = basis * keep.ravel()[:, None]; w = 1e3
    caps, _ = nnls(np.vstack([A, w * A.sum(0) / A.shape[0]]), np.concatenate([tgt.ravel(), [w * tgt.sum() / A.shape[0]]]))
    K = habitat.capacity_map((np.array(rows), caps), depth)
    return caps, K, float(np.sqrt(np.mean((K * keep - tgt) ** 2)) / tgt.mean())

f = lambda v: ' '.join(f'{x:7.2f}' for x in v)
for fid in ('mobile_epifauna', 'norway_lobster', 'benthic_infauna'):
    sp = S[fid]; g = sp['growth_rate'] * TPY
    K0 = habitat.capacity_map(habitat.parse_capacity_table(sp), depth)
    F = habitat.annual_impact_loss(fid, lib, maps, G)
    pairs = active_predation(fid, S, I, active_predators=active)
    m2 = sum(pairs.values())
    tgt = K0 * np.clip(1 - (F + m2) / g, 0, 1)
    M2c = np.zeros(G)
    for p, v in pairs.items():
        s = shape(p); M2c += v * s * tgt.sum() / (s * tgt).sum()
    print(f'\n=== {fid}: g {g:.3f}/yr, M2 {m2:.4f} ({", ".join(f"{p} {v:.4f}" for p, v in pairs.items())}), F mean {F.mean():.3f}')
    print(f'bands (cells {NC})        ' + ' '.join(f'{b:>7s}' for b in BAND))
    print('target B* t/cell        ', f(bands(tgt)))
    print('F (trawl, fished)       ', f(bands(F)))
    print('M2 even                 ', f([m2] * 4))
    print('M2 at field placement   ', f(bands(M2c, tgt)))
    print('K today                 ', f(bands(K0)))
    keepA = 1 - (F + M2c) / g
    print('keep A min %.3f, cells <= 0: %d' % (keepA.min(), int((keepA <= 0).sum())))
    capsA, KA, rmsA = fit(np.clip(keepA, 0, 1), ROWS[fid], tgt)
    print('A: K rows', [round(c, 2) for c in capsA], 'rms %.0f %%' % (100 * rmsA))
    print('A: K                    ', f(bands(KA)))
    print('A: K / K today          ', f(np.array(bands(KA)) / np.array(bands(K0))))
    print('A: B* fished (=target)  ', f(bands(KA * np.clip(keepA, 0, 1))))
    print('A: P/B = Z at B*, fished', f(bands(F + M2c, tgt)))
    print('A: B* unfished, M2 field', f(bands(KA * np.clip(1 - M2c / g, 0, 1))), ' total x%.2f of fished' % ((KA * np.clip(1 - M2c / g, 0, 1)).sum() / tgt.sum()))
    print('A: B* unfished, M2 even (engine start today)', f(bands(KA * np.clip(1 - m2 / g, 0, 1))))
    print('today: B* unfished, M2 field', f(bands(K0 * np.clip(1 - M2c / g, 0, 1))))
    # way B
    comp = np.ones(G)
    if fid == 'mobile_epifauna':
        num = sum(st * r for st, r in members.values()); den = sum(st for st, r in members.values())
        rc = num / den; comp = rc / (rc * tgt).sum() * tgt.sum()
        print('B: member r_max by band ', f(bands(rc)), '(relative, biomass-weighted mean 1:', f(bands(comp)), ')')
    for name, tf in (('C&B 2005', 10 ** (0.007 * (Tbed - Tbed.mean()))), ('Q10 2', 2 ** ((Tbed - Tbed.mean()) / 10))):
        phi = comp * tf; phi = phi / (phi * tgt).sum() * tgt.sum()
        gB = g * phi
        print(f'B[{name}]: g(c)/g        ', f(bands(phi)))
        print(f'B[{name}]: B* fished, K today, M2 field', f(bands(K0 * np.clip(1 - (F + M2c) / gB, 0, 1))))
        capsB, KB, rmsB = fit(np.clip(1 - (F + M2c) / gB, 0, 1), ROWS[fid], tgt)
        print(f'B[{name}]: K refit / K today', f(np.array(bands(KB)) / np.array(bands(K0))), ' rms %.0f %%' % (100 * rmsB))
    print('bed temperature (C)     ', f(bands(Tbed)))

"""Biomass-weighted group values for benthivorous_fish from this note's own tables.

Usage: python3 -I group_weighting.py <tables_dir>
Reads tables/ices_bed_mass_bins.csv, ices_items_group_reading.csv, dapstom_items_per_stomach.csv (written by
ices_parts.py and dapstom_parts.py). Member weights: long-run GOV biomass shares from
../../Fiskgrupper i rutan/benthivores/scripts/group_weights.py (members of the seven-species set only; the
remaining 6.5 % - rays, hagfish, gurnard, weever, others - are left out). Each value is renormalised over the
members that carry data for it; the covered weight is printed.
"""
import sys

import pandas as pd

T = sys.argv[1]
GW = {'haddock': 0.386, 'cod': 0.314, 'long_rough_dab': 0.126, 'dab': 0.045, 'plaice': 0.038,
      'witch': 0.017, 'lemon_sole': 0.009}


def wmean(vals):
    vals = {k: v for k, v in vals.items() if v == v}
    w = sum(GW[k] for k in vals)
    return sum(GW[k] * v for k, v in vals.items()) / w, w


def show(label, vals):
    m, w = wmean(vals)
    members = ', '.join(f'{k} {v:.3g}' for k, v in vals.items())
    print(f'{label:58s} {m:10.3f}   covered weight {w:.3f} of 0.935   [{members}]')


b = pd.read_csv(f'{T}/ices_parts_mass_brackets.csv').set_index('sp')
print('1. Parts share of bed-prey wet mass (ICES; members with mass data; brackets as in ices_parts_stdout.txt 4)')
for col, lab in (('lo', 'lo (counted items below the floor)'), ('oph_s1', 'arms, stage 0/1 mass only'),
                 ('oph', 'arms (uncounted ophiuroid mass net of cruise control)'), ('oph_biv', 'arms + bivalve siphons'),
                 ('hi', 'hi (all uncounted + small soft-class mass)')):
    show('  ' + lab, b[col].to_dict())
for col in ('oph', 'oph_biv'):
    v = b[col].to_dict()
    v['haddock'] = 0.33        # [J] ophiuroid share of haddock bed mass taken as arms (Mattson 1992 via Skold 1994 [S])
    show(f'  {col}, haddock at [J] 0.33 (its ophiuroid mass = arms)', v)
print()
g = pd.read_csv(f'{T}/ices_items_group_reading.csv').set_index('sp')
print('2. Bed items per stomach with prey (ICES individual stomachs). Branch 1: haddock net of its failed control')
print('   (its uncounted mass carries no parts information). Branch 2: haddock raw (its uncounted ophiuroid mass = arms,')
print('   polychaete mass = fragments).')
for col, lab in (('counted', 'counted items (lower bound)'), ('items_S1', 'arms from stage-0/1 mass only'),
                 ('items_A', 'counted + arms (2 mg)'), ('items_A_few', 'counted + arms (10 mg)'),
                 ('items_A_many', 'counted + arms (0.5 mg)'), ('items_B', 'counted + arms + siphons'),
                 ('items_C', 'counted + arms + siphons + polychaete fragments'), ('items_C_many', 'same at the lightest part masses')):
    v1 = g[col].to_dict()
    show(f'  B1 {lab}', v1)
    v2 = dict(v1)
    v2['haddock'] = g.loc['haddock', 'items_raw']
    if col != 'counted':
        show(f'  B2 {lab}', v2)
perkg = (g.items_C / (g.W / 1000)).to_dict()
show('  B1 items_C per kg predator (median W)', perkg)
print()
dp = pd.read_csv(f'{T}/dapstom_items_per_stomach.csv').set_index('sp')
print('3. DAPSTOM minimum number of bed items per non-empty stomach (all seven members)')
show('  mean', dp.bed_mean.to_dict())
show('  p90', dp.bed_p90.to_dict())
show('  ophiuroid items', dp.ophiuroid_mean.to_dict())
show('  bivalve items', dp.bivalve_mean.to_dict())
show('  polychaete items', dp.polychaete_mean.to_dict())
print()
print('4. Bites per day = items in the stomach / residence time of an item, 1 d - 0.5 d [J]')
for lab, col, raw in (('counted only', 'counted', False), ('B1 arms+siphons+fragments', 'items_C', False),
                      ('B2 same, haddock raw', 'items_C', True), ('B1 lightest parts', 'items_C_many', False),
                      ('B1 arms stage 0/1 only', 'items_S1', False)):
    v = g[col].to_dict()
    if raw:
        v['haddock'] = g.loc['haddock', 'items_raw']
    m, w = wmean(v)
    print(f'  {lab:28s} {m / 1.0:8.1f} - {m / 0.5:8.1f} bites/d per fish (covered weight {w:.3f})')

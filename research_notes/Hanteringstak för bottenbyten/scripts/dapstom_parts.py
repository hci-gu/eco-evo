"""Bed-prey items per stomach and explicitly named parts in DAPSTOM (Cefas fish stomach records),
North Sea (IVa-c) and subdivision 21 (Kattegat), all years, for the benthivore members.

Usage: python3 -I dapstom_parts.py <dapstom_dir> <out_dir>
<dapstom_dir> holds dapstom_<SP>.csv from dapstom_fetch.sh (downloads: data only, never executed).

DAPSTOM gives, per predator and prey taxon, the MINIMUM NUMBER of individuals (no weights). A cropped
part is entered either under a name that says so (e.g. 'MACTRIDAE (SIPHONS)') or under the taxon, as at
least one individual. Counts are therefore a lower bound on bites. Pooled records (Pooled == 'y') hold
'Number of stomachs' fish: per-stomach values divide by it and include empties in the pool.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SP = {'HAD': 'haddock', 'COD': 'cod', 'PLA': 'long_rough_dab', 'DAB': 'dab', 'PLE': 'plaice', 'WIT': 'witch', 'LEM': 'lemon_sole'}
BEDGROUP = {'Polychaete': 'polychaete', 'Annelid': 'polychaete', 'Bivalve': 'bivalve', 'Ophiuroid': 'ophiuroid',
            'Urchin': 'other_echinoderm', 'Echinoderm': 'other_echinoderm', 'Starfish': 'other_echinoderm',
            'Holothurian': 'other_echinoderm', 'Gastropod': 'gastropod_other_mollusc', 'Mollusc': 'gastropod_other_mollusc',
            'Chiton': 'gastropod_other_mollusc', 'Scaphopod': 'gastropod_other_mollusc', 'Nemertea': 'other_worm',
            'Priapulid': 'other_worm', 'Sipunculid': 'other_worm', 'Echiura': 'other_worm', 'Amphipod': 'small_crustacean',
            'Cumacean': 'small_crustacean', 'Isopod': 'small_crustacean', 'Tanid': 'small_crustacean', 'Mysid': 'mysid',
            'Crab': 'decapod', 'Shrimp': 'decapod', 'Anomura': 'decapod', 'Lobsters': 'decapod', 'Anemone': 'other_bed'}
PART_RE = re.compile(r'SIPHON|\bARMS?\b|FRAGMENT|\bTAILS?\b|\bHEADS?\b|\bPALPS?\b|\bFOOT\b|\bDISCS?\b', re.I)
RAZOR_RE = re.compile(r'^(?:ENSIS|CULTELLUS|SOLEN|PHAXAS|PHARUS)', re.I)

out = []


def say(s=''):
    print(s)
    out.append(s)


frames = []
for code, name in SP.items():
    f = os.path.join(D, f'dapstom_{code}.csv')
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f, on_bad_lines='skip', low_memory=False)
    d['sp'] = name
    frames.append(d)
d = pd.concat(frames, ignore_index=True)
d['div'] = d['Ices division'].astype(str).str.strip().str.upper().str.replace('IVB/IVC', 'IVBC')
d['nst'] = pd.to_numeric(d['Number of stomachs'], errors='coerce').fillna(1).clip(lower=1)
d['minN'] = pd.to_numeric(d['Minimum number'], errors='coerce').fillna(0)
d['era'] = pd.cut(d.Year, [0, 1950, 2000, 3000], right=False, labels=['<1950', '1950-99', '>=2000']).astype(str)
d['pname'] = d['Prey Latin name'].astype(str) + ' | ' + d['Prey common name'].astype(str)
d['cls'] = d['Prey group'].astype(str).str.strip().map(BEDGROUP).fillna('nonbed')
d['empty'] = d['Prey group'].astype(str).str.strip().eq('Empty') | d['Prey Latin name'].astype(str).str.upper().eq('EMPTY')
d['part_named'] = d.pname.str.contains(PART_RE) & d.cls.ne('nonbed')
d['razor'] = d['Prey Latin name'].astype(str).str.contains(RAZOR_RE)
d['pooled'] = d.Pooled.astype(str).str.lower().eq('y')

say('DAPSTOM, North Sea IVa-c + SD21 (Kattegat), benthivore members, all years')
say()
say('1. Coverage (stomachs; pooled = fish in pooled records)')
st = d.groupby(['sp', 'Predator ID']).agg(nst=('nst', 'first'), pooled=('pooled', 'first'), year=('Year', 'first'),
                                          era=('era', 'first'), div=('div', 'first'), L=('Mean length of predator', 'first'),
                                          empty_only=('empty', 'all')).reset_index()
cov = st.groupby('sp').agg(records=('nst', 'size'), stomachs=('nst', 'sum'),
                           indiv=('pooled', lambda x: (~x).sum()), pooled_fish=('nst', lambda x: 0),
                           years=('year', lambda x: f'{x.min()}-{x.max()}'))
cov['pooled_fish'] = st[st.pooled].groupby('sp').nst.sum()
cov['indiv_nonempty'] = st[~st.pooled & ~st.empty_only].groupby('sp').size()
say(cov.fillna(0).to_string())
say()
say('2. Prey names that name a part (bed classes): records, minimum number')
pn = d[d.part_named]
say(pn.groupby(['sp', 'pname']).agg(records=('minN', 'size'), minN=('minN', 'sum')).to_string() if len(pn) else '  none')
say()
say('3. Share of bed-prey items (minimum number) and records that are named parts, and razor-clam records')
say('   (Ensis, Cultellus, Phaxas: siphon tips and feet are what most flatfish take, but spat are whole [J])')
rows = []
for sp, x in d[d.cls.ne('nonbed')].groupby('sp'):
    biv = x[x.cls == 'bivalve']
    rows.append(dict(sp=sp, bed_records=len(x), bed_items=x.minN.sum(), named_part_items=x[x.part_named].minN.sum(),
                     named_part_share_items=x[x.part_named].minN.sum() / max(x.minN.sum(), 1),
                     bivalve_items=biv.minN.sum(), siphon_share_of_bivalve_items=biv[biv.part_named].minN.sum() / max(biv.minN.sum(), 1),
                     siphon_share_of_bivalve_records=biv.part_named.mean() if len(biv) else np.nan,
                     razor_share_of_bivalve_records=biv.razor.mean() if len(biv) else np.nan,
                     ophiuroid_share_of_bed_records=(x.cls == 'ophiuroid').mean()))
T3 = pd.DataFrame(rows)
say(T3.to_string(index=False, float_format=lambda v: f'{v:.3f}'))
T3.to_csv(f'{OUT}/dapstom_named_parts.csv', index=False)
say()
say('3b. Named siphons by era and division (plaice, dab, others where present)')
x = d[d.cls.eq('bivalve')]
say(x.groupby(['sp', 'era']).agg(bivalve_records=('minN', 'size'), siphon_records=('part_named', 'sum'),
                                 siphon_items=('minN', lambda v: v[x.loc[v.index, 'part_named']].sum()),
                                 bivalve_items=('minN', 'sum')).to_string())
say()
say('3c. Plaice bivalve records by year and division: named siphons vs all bivalves (years with siphons)')
x = d[(d.sp == 'plaice') & d.cls.eq('bivalve')]
t = x.groupby(['Year', 'div']).agg(bivalve_records=('minN', 'size'), bivalve_items=('minN', 'sum'),
                                   siphon_records=('part_named', 'sum'))
t['siphon_items'] = x[x.part_named].groupby(['Year', 'div']).minN.sum()
t = t.fillna(0)
say(t[t.siphon_records > 0].to_string())
say()
say('3d. Minimum number per record: share of bed-prey records with minimum number 1, by class (individual stomachs)')
x = d[d.cls.ne('nonbed') & ~d.pooled]
say(x.groupby(['sp', 'cls']).minN.agg(records='size', share_minN_1=lambda v: (v == 1).mean(), mean='mean', max='max').unstack(0)['share_minN_1'].to_string(float_format=lambda v: f'{v:.2f}'))
say()
say('4. Bed-prey items (minimum number) per non-empty stomach, individual stomachs')
b = d[d.cls.ne('nonbed') & ~d.pooled]
per = b.groupby(['sp', 'Predator ID', 'cls']).minN.sum().unstack(fill_value=0)
ind = st[~st.pooled & ~st.empty_only].set_index(['sp', 'Predator ID'])
per = per.reindex(ind.index, fill_value=0)
per['bed'] = per.sum(axis=1)
per = per.join(ind[['era', 'div', 'L']])
rows = []
for sp, x in per.groupby(level=0):
    r = dict(sp=sp, stomachs=len(x), L_med=pd.to_numeric(x.L, errors='coerce').median(), bed_mean=x.bed.mean(),
             bed_med=x.bed.median(), bed_p90=x.bed.quantile(.9), bed_max=x.bed.max(), with_bed=(x.bed > 0).mean())
    for c in ['ophiuroid', 'bivalve', 'polychaete', 'small_crustacean', 'decapod']:
        r[f'{c}_mean'] = x[c].mean() if c in x else 0.0
    rows.append(r)
T4 = pd.DataFrame(rows)
say(T4.T.to_string(float_format=lambda v: f'{v:.2f}'))
T4.to_csv(f'{OUT}/dapstom_items_per_stomach.csv', index=False)
say()
say('4b. Same by era (mean / p90 bed items; n stomachs)')
say(per.groupby([per.index.get_level_values(0), 'era']).bed.agg(['size', 'mean', 'median', lambda v: v.quantile(.9)]).rename(
    columns={'<lambda_0>': 'p90'}).to_string(float_format=lambda v: f'{v:.2f}'))
say()
say('4c. Same by division (n >= 20)')
t = per.groupby([per.index.get_level_values(0), 'div']).bed.agg(['size', 'mean', 'median', lambda v: v.quantile(.9)]).rename(columns={'<lambda_0>': 'p90'})
say(t[t['size'] >= 20].to_string(float_format=lambda v: f'{v:.2f}'))
say()
say('5. Pooled records: bed items (minimum number) per fish = sum / Number of stomachs (empties in the pool included)')
bp = d[d.cls.ne('nonbed') & d.pooled]
pp = bp.groupby(['sp', 'Predator ID']).minN.sum()
sp_ = st[st.pooled].set_index(['sp', 'Predator ID'])
pp = pp.reindex(sp_.index, fill_value=0)
say(pd.DataFrame({'fish': sp_.nst.groupby(level=0).sum(), 'items': pp.groupby(level=0).sum()}).assign(
    items_per_fish=lambda v: v['items'] / v['fish']).to_string(float_format=lambda v: f'{v:.2f}'))
open(f'{OUT}/dapstom_parts_stdout.txt', 'w').write('\n'.join(out) + '\n')

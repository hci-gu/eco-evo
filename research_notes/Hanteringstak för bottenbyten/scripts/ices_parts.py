"""Cropped parts vs whole animals among the BED prey of the benthivorous_fish members, ICES Stomach
Content Database (public download already on disk).

Usage:
  python3 -I ices_parts.py <ices_all_dir> <q3_worms_records.json> <worms_dir> <out_dir>

<ices_all_dir>      research_notes/"Fodoniva och mattnad i falt" (Swedish letters)/data/A_ices_stomach/all
<q3_worms_records>  research_notes/"Mattnad hos bottenbyten" (Swedish letters)/data/Q3_ices_items/worms_records.json
<worms_dir>         data/worms of this note (rec_<AphiaID>.json, WoRMS AphiaRecordByAphiaID)
Reads the downloads as data only.

Region: North Sea and Skagerrak/Kattegat with the areas of ../../Fiskgrupper i rutan/benthivores/scripts/
benth_common.py (Kattegat, Skagerrak, NNS, CSNS; the Sound / Belts / Baltic excluded).
Members: cod, haddock, long rough dab, dab, plaice, witch, lemon sole (only cod, haddock, long rough dab
and plaice have records in the region).

Parts are not flagged in the database. Three bins per bed-prey row:
  uncounted  Weight > 0 but Count missing or 0: weighed, not countable (fragments with no countable
             disc / shell / head). Can be cropped parts OR whole animals broken by digestion; the
             control is the same cruise's uncounted share of whole-swallowed crustaceans.
  small      counted, mass per item below a whole-animal floor (J): ophiuroid 10 mg, bivalve 5 mg,
             polychaete 5 mg; run at x0.5 and x2 (cropped part or a juvenile; the SE/DK cruises
             weigh to 0.01 g, so this bin is only resolved in the DE/NL/NO cruises).
  whole      counted, mass per item at or above the floor.
Notes naming parts ('broken Ophiuroidea', 'hale' (tail), 'hoved' (head), ...) are listed apart.
Norwegian 'Grouped weight' rows repeat one weight over the length-class rows of a taxon: collapsed to
one row per (stomach, taxon, digestion stage) with the summed count.
Weights in g (mg rows converted). Records with Number > 1 are pooled stomachs (totals): per-stomach
values divide by Number and include any empties inside the pool.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

D, Q3W, WDIR, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)

PRED = {'126436': 'cod', '126437': 'haddock', '127137': 'long_rough_dab', '127139': 'dab',
        '127143': 'plaice', '127136': 'witch', '127140': 'lemon_sole', '127160': 'lemon_sole'}
# Biomass weights of the members (Fiskgrupper i rutan/benthivores/scripts/group_weights.py, long-run GOV)
GW = {'haddock': 0.386, 'cod': 0.314, 'long_rough_dab': 0.126, 'dab': 0.045, 'plaice': 0.038,
      'witch': 0.017, 'lemon_sole': 0.009}
FLOOR = {'ophiuroid': 0.010, 'bivalve': 0.005, 'polychaete': 0.005}   # g per whole item (J)
# Mass of one cropped part (g wet), central / low / high (D/J, see stomach_parts.md):
PART = {'ophiuroid': (0.002, 0.0005, 0.010), 'bivalve': (0.003, 0.001, 0.010),
        'polychaete': (0.010, 0.003, 0.030), 'echinoderm_unid': (0.002, 0.0005, 0.010)}


def area_of(lat, lon):
    """Copy of benth_common.area_of (Kattegat, Skagerrak, NNS, CSNS)."""
    if lat != lat or lon != lon:
        return 'na'
    if 55.5 <= lat < 57.75 and 10.3 <= lon <= 13:
        return 'Kattegat'
    if lat >= 57.0 and lon <= 13:
        lon_line = 8.6 + (lat - 57.12) * (7.05 - 8.6) / (58.0 - 57.12)
        if lat <= 59.2 and lon >= lon_line:
            return 'Skagerrak'
    if lat >= 57.5 and -4 <= lon <= 13:
        return 'NNS'
    if 51 <= lat < 57.5 and -4 <= lon <= 9:
        return 'CSNS'
    if lon > 13 or (lat < 57.5 and lon > 9):
        return 'Baltic_or_Belts'
    return 'other'


W = {str(r['AphiaID']): r for r in json.load(open(Q3W))}
for f in glob.glob(os.path.join(WDIR, 'rec_*.json')):
    try:
        r = json.load(open(f))
        W[str(r['AphiaID'])] = r
    except Exception:
        pass


def pclass(aid):
    r = W.get(aid)
    if aid == '0' or r is None:
        return 'unidentified' if aid == '0' else 'no_worms'
    ph, cl, od, fam, gen, name = (r.get(k) or '' for k in ('phylum', 'class', 'order', 'family', 'genus', 'scientificname'))
    if cl == 'Ophiuroidea':
        return 'ophiuroid'
    if cl == 'Bivalvia':
        return 'bivalve'
    if cl == 'Polychaeta' or name in ('Annelida', 'Polychaeta'):
        return 'polychaete'
    if name == 'Echinodermata':
        return 'echinoderm_unid'
    if cl in ('Echinoidea', 'Holothuroidea', 'Asteroidea', 'Crinoidea'):
        return 'other_echinoderm'
    if cl in ('Gastropoda', 'Scaphopoda', 'Polyplacophora') or name == 'Mollusca':
        return 'gastropod_other_mollusc'
    if ph in ('Nemertea', 'Priapulida', 'Sipuncula') or name in ('Sipuncula', 'Echiura', 'Echiurus') or od == 'Echiuroidea':
        return 'other_worm'
    if od in ('Amphipoda', 'Cumacea', 'Isopoda', 'Tanaidacea') and not name.startswith(('Themisto', 'Hyperi')) and fam != 'Hyperiidae':
        return 'small_crustacean'
    if od == 'Mysida':
        return 'mysid'
    if od == 'Decapoda':
        if fam in ('Pasiphaeidae', 'Sergestidae', 'Oplophoridae'):
            return 'pelagic'
        return 'decapod'
    if od == 'Euphausiacea' or cl in ('Copepoda', 'Hexanauplia') or fam == 'Hyperiidae' or gen == 'Themisto':
        return 'pelagic'
    if cl in ('Teleostei', 'Actinopteri', 'Elasmobranchii', 'Petromyzonti') or name in ('Pisces', 'Osteichthyes', 'Actinopterygii', 'Gnathostomata'):
        return 'fish'
    if cl == 'Cephalopoda':
        return 'cephalopod'
    if name in ('Crustacea', 'Arthropoda', 'Malacostraca', 'Decapoda'):
        return 'crustacean_unid'
    return 'other'


BED = ['ophiuroid', 'bivalve', 'polychaete', 'echinoderm_unid', 'other_echinoderm', 'gastropod_other_mollusc',
       'other_worm', 'small_crustacean', 'mysid', 'decapod']
SOFT = ['ophiuroid', 'bivalve', 'polychaete', 'echinoderm_unid']        # croppable classes
CONTROL = ['small_crustacean', 'mysid', 'decapod']                     # whole-swallowed control

fi = pd.read_csv(f'{D}/File_information.csv', on_bad_lines='skip')
h = pd.read_csv(f'{D}/HaulInformation.csv', on_bad_lines='skip', low_memory=False)
pr = pd.read_csv(f'{D}/PredatorInformation.csv', on_bad_lines='skip', low_memory=False)
p = pd.read_csv(f'{D}/PreyInformation.csv', on_bad_lines='skip', low_memory=False)
h['area'] = [area_of(a, b) for a, b in zip(h.ShootLat, h.ShootLong)]
h = h[h.area.isin(['Kattegat', 'Skagerrak', 'NNS', 'CSNS'])]
pr['A'] = pr.AphiaIDPredator.astype(str)
pr = pr[pr.tblHaulID.isin(h.tblHaulID) & pr.A.isin(PRED)].merge(h[['tblHaulID', 'area', 'Depth', 'ShootLat', 'ShootLong']], on='tblHaulID')
pr = pr.merge(fi[['tblUploadID', 'CruiseID']], on='tblUploadID', how='left')
pr['sp'] = pr.A.map(PRED)
pr['Number'] = pd.to_numeric(pr.Number, errors='coerce').fillna(1)
pr['Lcm'] = pd.to_numeric(pr.Length, errors='coerce')
iw = pd.to_numeric(pr.IndWgt, errors='coerce')
iw = np.where(pr.CruiseID.astype(str).str.startswith('DK2195'), iw * 1000, iw)   # DK 2023-25 in kg
pr['Wg'] = np.where(np.isfinite(iw) & (iw > 0), iw, 0.01 * pr.Lcm ** 3)          # else W = 0.01 L^3 (J)
pr['Lclass'] = pd.cut(pr.Lcm, [0, 25, 40, 200], right=False, labels=['<25', '25-40', '>=40']).astype(str)
pr['pooled'] = pr.Number > 1

p = p[p.tblPredatorInformationID.isin(pr.tblPredatorInformationID)].copy()
p['aid'] = pd.to_numeric(p.AphiaIDPrey, errors='coerce').fillna(0).astype(int).astype(str)
p['g'] = pd.to_numeric(p.Weight, errors='coerce') * p.UnitWgt.map({'g': 1.0, 'mg': 0.001})
p['Count'] = pd.to_numeric(p.Count, errors='coerce')
p['DigestionStage'] = pd.to_numeric(p.DigestionStage, errors='coerce').map(lambda x: 'na' if x != x else str(int(x)))
p = p.merge(pr[['tblPredatorInformationID', 'CruiseID']], on='tblPredatorInformationID')
# collapse Norwegian grouped weights
grp = p.Notes.astype(str).str.contains('Grouped weight')
pg = p[grp]
ndiff = pg.groupby(['tblPredatorInformationID', 'aid', 'DigestionStage']).g.nunique()
pg = pg.groupby(['tblPredatorInformationID', 'aid', 'DigestionStage'], as_index=False).agg(
    g=('g', 'max'), Count=('Count', lambda x: x.sum(min_count=1)), Notes=('Notes', 'first'),
    UnitWgt=('UnitWgt', 'first'), CruiseID=('CruiseID', 'first'))
p = pd.concat([p[~grp], pg], ignore_index=True)
p = p.merge(pr[['tblPredatorInformationID', 'sp', 'area', 'Lclass', 'Number', 'Wg', 'pooled']], on='tblPredatorInformationID')
p['cls'] = p.aid.map(pclass)
p.loc[p.aid.eq('0') & p.OtherItems.notna(), 'cls'] = 'other_items'
p['counted'] = p.Count > 0
p['weighed'] = p.g > 0
p['bin'] = np.where(~p.counted & p.weighed, 'uncounted', 'whole')
p['pim'] = np.where(p.counted & p.weighed, p.g / p.Count, np.nan)
for c, fl in FLOOR.items():
    m = (p.cls == c) & p.counted & p.weighed
    p.loc[m & (p.pim < fl), 'bin'] = 'small'
p.loc[~p.counted & ~p.weighed, 'bin'] = 'none'
# per-cruise control: uncounted share of whole-swallowed crustacean mass in the same predator x cruise
# (predator-wide value where a cruise has no crustacean mass)
_c = p[p.cls.isin(['small_crustacean', 'mysid', 'decapod']) & p.weighed]
_cc = _c.assign(u=np.where(_c.bin == 'uncounted', _c.g, 0.0)).groupby(['sp', 'CruiseID'])[['u', 'g']].sum()
_cs = _c.assign(u=np.where(_c.bin == 'uncounted', _c.g, 0.0)).groupby('sp')[['u', 'g']].sum()
ctrl_cruise = (_cc.u / _cc.g).to_dict()
ctrl_sp = (_cs.u / _cs.g).to_dict()
p['ctrl'] = [ctrl_cruise.get((a, c), ctrl_sp.get(a, 0.0)) for a, c in zip(p.sp, p.CruiseID)]
p['net'] = 1 - p.ctrl
p['stage1'] = p.DigestionStage.isin(['0', '1', 'na'])
p['note_part'] = p.Notes.astype(str).str.contains(r'broken|hale|hoved|stykk|parts|fragment|arm', case=False, regex=True) & \
    ~p.Notes.astype(str).str.contains('armiger')

out = []


def say(s=''):
    print(s)
    out.append(s)


say('ICES Stomach Content Database: bed prey of the benthivore members, North Sea + Skagerrak/Kattegat')
say(f'grouped-weight collapse: {len(pg)} rows; groups with differing weights: {(ndiff > 1).sum()}')
say()
say('1. Coverage: predator records with >= 1 prey row (individual / pooled; fish in pools)')
cov = pr[pr.tblPredatorInformationID.isin(p.tblPredatorInformationID)]
t = cov.groupby(['sp', 'area']).agg(rec=('Number', 'size'), indiv=('pooled', lambda x: (~x).sum()), pooled_rec=('pooled', 'sum'),
                                    fish=('Number', 'sum'), L_med=('Lcm', 'median'), years=('Year', lambda x: f'{x.min()}-{x.max()}'),
                                    cruises=('CruiseID', 'nunique'))
say(t.to_string())
say()
say('2. Bed-prey wet mass by class and bin (g; share of the class mass). uncounted = weighed, no count.')
say('   ctrl = the same predator x cruise set\'s whole-swallowed crustaceans (small crustaceans, mysids, decapods).')
bed = p[p.cls.isin(BED) & p.weighed]
rows = []
for sp, d in bed.groupby('sp'):
    tot = d.g.sum()
    for c in BED:
        dc = d[d.cls == c]
        if len(dc) == 0:
            continue
        m = dc.groupby('bin').g.sum()
        rows.append(dict(sp=sp, cls=c, rows=len(dc), g=dc.g.sum(), share_of_bed=dc.g.sum() / tot,
                         uncounted=m.get('uncounted', 0) / dc.g.sum(), small=m.get('small', 0) / dc.g.sum(),
                         stage2_in_uncounted=(dc[(dc.bin == 'uncounted') & (dc.DigestionStage == '2')].g.sum() /
                                              max(dc[dc.bin == 'uncounted'].g.sum(), 1e-12)),
                         note_part_rows=int(dc.note_part.sum())))
T2 = pd.DataFrame(rows)
say(T2.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
T2.to_csv(f'{OUT}/ices_bed_mass_bins.csv', index=False)
say()
say('3. Uncounted mass share by cruise: soft (croppable) classes vs the crustacean control.')
say('   excess = soft - ctrl: the part of "uncounted" not explained by digestion / the cruise\'s convention.')
rows = []
for (sp, cr), d in bed.groupby(['sp', 'CruiseID']):
    s, c = d[d.cls.isin(SOFT)], d[d.cls.isin(CONTROL)]
    if s.g.sum() <= 0:
        continue
    us = s[s.bin == 'uncounted'].g.sum() / s.g.sum()
    uc = c[c.bin == 'uncounted'].g.sum() / c.g.sum() if c.g.sum() > 0 else np.nan
    rows.append(dict(sp=sp, cruise=cr, area=d.area.mode().iat[0], soft_g=s.g.sum(), soft_rows=len(s), soft_uncounted=us,
                     ctrl_g=c.g.sum(), ctrl_rows=len(c), ctrl_uncounted=uc, excess=us - uc if uc == uc else np.nan))
T3 = pd.DataFrame(rows)
say(T3.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
T3.to_csv(f'{OUT}/ices_uncounted_by_cruise.csv', index=False)
say()
say('4. Parts share of bed-prey MASS per predator, brackets (uncounted mass netted by the PER-CRUISE control):')
say('   lo      = counted-small ophiuroid / bivalve rows (the narrowest reading)')
say('   oph     = lo + uncounted ophiuroid and unidentified-echinoderm mass x (1 - cruise ctrl)  [arms; control holds]')
say('   oph_s1  = same, uncounted mass at digestion stage 0/1/na only (stage 2 = skeletal remains left out)')
say('   oph_biv = oph + uncounted bivalve mass x (1 - cruise ctrl)  [siphons/feet OR crushed shells: ambiguous]')
say('   hi      = all small + all uncounted soft-class mass (polychaetes included; no control)')


def brackets(d):
    tot = d.g.sum()
    lo = d[(d.bin == 'small') & d.cls.isin(['ophiuroid', 'bivalve'])].g.sum()
    u = d[d.bin == 'uncounted']
    oe = u[u.cls.isin(['ophiuroid', 'echinoderm_unid'])]
    oph = lo + (oe.g * oe.net).sum()
    oph_s1 = lo + (oe.g * oe.net * oe.stage1).sum()
    bv = u[u.cls == 'bivalve']
    oph_biv = oph + (bv.g * bv.net).sum()
    hi = d[d.bin.isin(['small', 'uncounted']) & d.cls.isin(SOFT)].g.sum()
    return dict(bed_g=tot, lo=lo / tot, oph=oph / tot, oph_s1=oph_s1 / tot, oph_biv=oph_biv / tot, hi=hi / tot)


rows = [dict(sp=sp, **brackets(d)) for sp, d in bed.groupby('sp')]
T4 = pd.DataFrame(rows).set_index('sp')
say(T4.to_string(float_format=lambda x: f'{x:.3f}'))
T4.to_csv(f'{OUT}/ices_parts_mass_brackets.csv')
say()
say('4b. Same by area and length class (classes with >= 1 g of bed prey)')
rows = []
for (sp, a, lc), d in bed.groupby(['sp', 'area', 'Lclass']):
    if d.g.sum() < 1:
        continue
    rows.append(dict(sp=sp, area=a, L=lc, stomachs=d.tblPredatorInformationID.nunique(), **brackets(d)))
say(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.3f}'))
say()
say('4c. Floor sensitivity: share of counted soft-class ITEMS below the floor at x0.5 / x1 / x2 (1-mg cruises only)')
fine = bed[bed.CruiseID.astype(str).str.startswith(('DE', 'NL', 'NO')) & bed.counted & bed.cls.isin(list(FLOOR))]
for sp, d in fine.groupby('sp'):
    s = []
    for f in (0.5, 1, 2):
        fl = d.cls.map(FLOOR) * f
        s.append(f'{d[d.pim < fl].Count.sum() / d.Count.sum():.3f}')
    say(f'  {sp:15s} items {int(d.Count.sum()):5d}: ' + ' / '.join(s))
say()
say('4d. Same per class: counted items in the 1-mg cruises (DE, NL, NO), share below floor x0.5 / x1 / x2, median mg')
for (sp, c), d in fine.groupby(['sp', 'cls']):
    s_ = [f'{d[d.pim < FLOOR[c] * f].Count.sum() / d.Count.sum():.2f}' for f in (0.5, 1, 2)]
    wi = np.repeat((d.pim * 1000).values, d.Count.clip(upper=500).astype(int).values)
    say(f'  {sp:15s} {c:11s} items {int(d.Count.sum()):5d}  below floor ' + ' / '.join(s_) + f'   median {np.median(wi):6.1f} mg')
say()
say('4e. Counted plaice ophiuroid / bivalve rows in the 1-mg cruises (DE, NL): mass per item (mg) quantiles,')
say('    share of rows at the 1-mg recording floor, and Count == 1 rows (are they single pieces or lumps?)')
q = p[(p.sp == 'plaice') & p.CruiseID.astype(str).str.startswith(('DE', 'NL')) & p.counted & p.weighed & p.cls.isin(['ophiuroid', 'bivalve'])]
for c, d in q.groupby('cls'):
    w = d.pim * 1000
    one = d[d.Count == 1].g * 1000
    say(f'  {c:9s} rows {len(d):3d} items {int(d.Count.sum()):4d}  per item p10/p25/p50/p75/p90 '
        + '/'.join(f'{w.quantile(x):.1f}' for x in (.1, .25, .5, .75, .9))
        + f'  at 1 mg {(w.round(3) <= 1.0).mean():.2f}  <= 5 mg {(w <= 5).mean():.2f}'
        + f'  | Count==1 rows {len(one)}: p25/p50/p75 ' + '/'.join(f'{one.quantile(x):.1f}' for x in (.25, .5, .75))
        + f'  | item-weighted median of items < 10 mg {np.median(np.repeat(w[w < 10].values, d[w < 10].Count.astype(int).values)):.1f}'
        + f', < 30 mg {np.median(np.repeat(w[w < 30].values, d[w < 30].Count.astype(int).values)):.1f}')
say()
say('5. Mass per counted item (mg wet) by class: median / p90 [n rows; n items]; all cruises and 1-mg cruises')
rows = []
cnt = p[p.counted & p.weighed & p.cls.isin(BED + ['fish', 'pelagic'])]
for (sp, c), d in cnt.groupby(['sp', 'cls']):
    w = d.pim * 1000
    f = d[d.CruiseID.astype(str).str.startswith(('DE', 'NL', 'NO'))].pim * 1000
    wi = np.repeat(w.values, d.Count.clip(upper=500).astype(int).values)
    rows.append(dict(sp=sp, cls=c, rows=len(d), items=int(d.Count.sum()), med_row=w.median(), p90_row=w.quantile(.9),
                     med_item=np.median(wi), p90_item=np.quantile(wi, .9), med_1mg=f.median() if len(f) else np.nan, n_1mg=len(f)))
T5 = pd.DataFrame(rows)
say(T5.to_string(index=False, float_format=lambda x: f'{x:.1f}'))
T5.to_csv(f'{OUT}/ices_item_mass.csv', index=False)
say()
say('5b. Pooled over the four predators, bed classes, item-weighted: median / p90 mg')
for c, d in cnt[cnt.cls.isin(BED)].groupby('cls'):
    wi = np.repeat((d.pim * 1000).values, d.Count.clip(upper=500).astype(int).values)
    say(f'  {c:25s} items {len(wi):6d}  median {np.median(wi):8.1f}  p90 {np.quantile(wi, .9):8.1f}')
say()
say('6. Items per stomach with any prey (individual stomachs; pooled records divided by Number)')
say('   bed_g = bed-prey wet mass per stomach; bed_g_s1 = without uncounted stage-2 soft-class mass; W = predator g')
st = pr[pr.tblPredatorInformationID.isin(p.tblPredatorInformationID)][['tblPredatorInformationID', 'sp', 'area', 'Lclass', 'Number', 'pooled', 'Wg', 'Lcm', 'ShootLat', 'ShootLong', 'Depth', 'CruiseID']].copy()
b = p[p.cls.isin(BED)]
agg = {}
agg['counted'] = b[b.counted].groupby('tblPredatorInformationID').Count.sum()
agg['bed_g'] = b[b.weighed].groupby('tblPredatorInformationID').g.sum()
agg['bed_g_s1'] = b[b.weighed & ~((b.bin == 'uncounted') & b.cls.isin(SOFT) & (b.DigestionStage == '2'))].groupby('tblPredatorInformationID').g.sum()
for k, (cen, lo, hi) in PART.items():
    sel = b[(b.bin == 'uncounted') & (b.cls == k) & ~((k == 'polychaete') & b.aid.map(lambda a: (W.get(a) or {}).get('family') == 'Aphroditidae' or a in ('129840', '129839')))]
    agg[f'um_{k}'] = sel.groupby('tblPredatorInformationID').g.sum()
    agg[f'un_{k}'] = (sel.g * sel.net).groupby(sel.tblPredatorInformationID).sum()
    agg[f'u1_{k}'] = (sel.g * sel.net * sel.stage1).groupby(sel.tblPredatorInformationID).sum()
for k, s_ in agg.items():
    st[k] = st.tblPredatorInformationID.map(s_).fillna(0)
for j, lab in ((0, 'c'), (2, 'few'), (1, 'many')):
    st[f'oph_{lab}'] = st.un_ophiuroid / PART['ophiuroid'][j] + st.un_echinoderm_unid / PART['echinoderm_unid'][j]
    st[f'biv_{lab}'] = st.un_bivalve / PART['bivalve'][j]
    st[f'ophraw_{lab}'] = st.um_ophiuroid / PART['ophiuroid'][j] + st.um_echinoderm_unid / PART['echinoderm_unid'][j]
st['oph_s1_c'] = st.u1_ophiuroid / PART['ophiuroid'][0] + st.u1_echinoderm_unid / PART['echinoderm_unid'][0]
st['poly_c'] = st.un_polychaete / PART['polychaete'][0]      # fragment reading (Aphroditidae excluded), net of control
pw = p[(p.cls == 'polychaete') & p.counted & p.weighed].groupby('sp').pim.median()
st['poly_whole'] = st.um_polychaete / st.sp.map(pw).fillna(0.1)
num = [c for c in st.columns if c.startswith(('um_', 'un_', 'u1_', 'oph', 'biv', 'poly'))] + ['counted', 'bed_g', 'bed_g_s1']
for c in num:
    st[c] = st[c] / st.Number
st['bed_pct_bw'] = 100 * st.bed_g / st.Wg
# item readings (counted bed items + parts):
st['items_A'] = st.counted + st.oph_c                       # arms only, net of control (central)
st['items_A_few'] = st.counted + st.oph_few
st['items_A_many'] = st.counted + st.oph_many
st['items_S1'] = st.counted + st.oph_s1_c                   # arms, stage 0/1 only
st['items_B'] = st.items_A + st.biv_c                       # + bivalve siphons
st['items_C'] = st.items_B + st.poly_c                      # + polychaete fragments (upper reading)
st['items_C_many'] = st.counted + st.oph_many + st.biv_many + st.un_polychaete / PART['polychaete'][1]
st['items_raw'] = st.counted + st.ophraw_c + st.um_polychaete / PART['polychaete'][0]   # C without control or bivalves
                                                                                         # (haddock conditional reading)
st['items_c'] = st.items_B
st.to_csv(f'{OUT}/ices_per_stomach.csv', index=False)
say('   readings: A = counted + arm pieces (uncounted ophiuroid/echinoderm mass net of the cruise control / 2 mg;')
say('   few/many at 5 / 0.5 mg); S1 = A on stage-0/1 mass only; B = A + bivalve siphons (net / 3 mg); C = B + polychaete')
say('   fragments (net / 10 mg); C_many = everything at the lightest part masses; raw = arms + polychaete fragments without')
say('   the control (the conditional reading for haddock, whose only modern cruise counts nothing).')
COLS = ['counted', 'items_S1', 'items_A', 'items_A_few', 'items_A_many', 'items_B', 'items_C', 'items_C_many', 'items_raw']
rows = []
for (sp, pooled), d in st.groupby(['sp', 'pooled']):
    r = dict(sp=sp, pooled=pooled, stomachs=int(d.Number.sum()), records=len(d), W_med=d.Wg.median(),
             bed_g=d.bed_g.mean(), bed_pct_bw=d.bed_pct_bw.mean())
    r.update({c: d[c].mean() for c in COLS})
    r['items_B_p90'] = d.items_B.quantile(.9)
    rows.append(r)
T6 = pd.DataFrame(rows)
say(T6.T.to_string(float_format=lambda x: f'{x:.2f}'))
T6.to_csv(f'{OUT}/ices_items_per_stomach.csv', index=False)
say()
say('6b. Individual stomachs by area x length class (means; n >= 15)')
rows = []
for (sp, a, lc), d in st[~st.pooled].groupby(['sp', 'area', 'Lclass']):
    if len(d) < 15:
        continue
    r = dict(sp=sp, area=a, L=lc, n=len(d), W=d.Wg.median())
    r.update({c: d[c].mean() for c in ['counted', 'items_S1', 'items_A', 'items_B', 'items_C', 'items_raw']})
    r['B_p90'] = d.items_B.quantile(.9)
    r['bed_g'] = d.bed_g.mean()
    r['ration_pct_bw_d'] = f'{d.bed_pct_bw.mean():.2f}-{2 * d.bed_pct_bw.mean():.2f}'
    r1 = (100 * d.bed_g_s1 / d.Wg).mean()
    r['ration_s1'] = f'{r1:.2f}-{2 * r1:.2f}'
    rows.append(r)
say(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
say('   ration_pct_bw_d = bed g in the stomach / residence 1 d - 0.5 d (J), % of body mass per day; ration_s1 = same')
say('   without uncounted stage-2 soft-class mass (skeletal remains).')
say('   bites/d = items / residence: x1 (1 d) to x2 (0.5 d) [J]. Benthivore Cmax ~108 kJ/kg/d = ~2.9-4.2 % BW/d of')
say('   bed prey at 2.6-3.75 kJ/g (library infauna / epifauna E).')
say()
say('6c. Group-reading table: individual stomachs, all areas pooled (means per stomach with prey)')
rows = []
small_items = b[(b.bin == 'small')].groupby('sp').Count.sum()
for sp, d in st[~st.pooled].groupby('sp'):
    r = dict(sp=sp, n=len(d), W=d.Wg.median(), bed_pct_bw=d.bed_pct_bw.mean())
    r.update({c: d[c].mean() for c in COLS})
    for c in ('items_A', 'items_B', 'items_C'):
        r[f'part_share_{c[-1]}'] = 1 - d.counted.sum() / max(d[c].sum(), 1e-9) + small_items.get(sp, 0) / max(d[c].sum(), 1e-9)
    rows.append(r)
T6c = pd.DataFrame(rows)
say(T6c.T.to_string(float_format=lambda x: f'{x:.3f}'))
T6c.to_csv(f'{OUT}/ices_items_group_reading.csv', index=False)
say()
say('6d. Counting control by digestion stage: share of rows counted, by class x DigestionStage (cruises with >= 100 bed rows)')
for (sp, cr), d in p[p.cls.isin(BED) & p.weighed].groupby(['sp', 'CruiseID']):
    if len(d) < 100:
        continue
    d = d.assign(k=np.where(d.cls.isin(CONTROL), 'crustacean(ctrl)', d.cls))
    t = d.groupby(['k', 'DigestionStage']).counted.agg(['size', 'mean']).unstack()
    say(f'  {sp} {cr}')
    say(t.to_string(float_format=lambda x: f'{x:.2f}'))
say()
say('6e. Stomachs inside the model box (57.7-58.4 N, 9.9-11.3 E): means per stomach with prey')
bx = st[st.ShootLat.between(57.7, 58.4) & st.ShootLong.between(9.9, 11.3)]
for sp, d in bx.groupby('sp'):
    say(f'  {sp:8s} n {len(d):3d}  depth med {d.Depth.median():5.0f} m  W med {d.Wg.median():5.0f} g  bed g {d.bed_g.mean():5.2f} '
        f'({d.bed_pct_bw.mean():.2f} % BW; without stage-2 uncounted {(100 * d.bed_g_s1 / d.Wg).mean():.2f} % BW)  cruises {sorted(set(d.CruiseID))}')
    say('    items: ' + '  '.join(f'{c} {d[c].mean():.0f}' for c in COLS))
for sp, d in bed[bed.tblPredatorInformationID.isin(bx.tblPredatorInformationID)].groupby('sp'):
    say('    mass brackets: ' + '  '.join(f'{k} {v:.3f}' for k, v in brackets(d).items()))
bb = b[b.tblPredatorInformationID.isin(bx.tblPredatorInformationID) & b.weighed]
for sp, d in bb.groupby('sp'):
    tot = d.g.sum()
    say(f'    {sp} bed mass {tot:.1f} g: ' + ', '.join(f'{c} {d[d.cls == c].g.sum() / tot:.2f} (uncounted {d[(d.cls == c) & (d.bin == "uncounted")].g.sum() / max(d[d.cls == c].g.sum(), 1e-9):.2f})'
                                                    for c in BED if (d.cls == c).any()))
say()
say('7. Notes naming parts (bed classes)')
say(p[p.note_part & p.cls.isin(BED + ['unidentified', 'other_items'])].groupby(['sp', 'cls', 'Notes']).size().to_string())
open(f'{OUT}/ices_parts_stdout.txt', 'w').write('\n'.join(out) + '\n')

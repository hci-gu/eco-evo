"""Field side of the per-group encounter rate and the factor field / model (B2 step, 2026-12-01).

Field ration per species and quarter from ICES single-fish stomachs ("Fest och svalt"/data/fish.csv, NS + Skagerrak +
Kattegat): per prey class j, I_j = (1 - P0) x share_j x mean over weighed fed fish of 24 R'(L, T, E_j) sqrt(S) / W
(square-root evacuation, WGSAM 2024, R' ~ E^-0.85; plaice and mackerel rows are judgement, common.py), % BW/d wet food.
Class shares (bed / fish / rest) from the content mass shares of the same species and quarter ("Bottenbytenas
funktionella respons"/tables/fish_records.csv); E_j the model's prey energies: bed per species from its sub-classes
(infauna-type 2.6, shrimps and crabs 3.75, Nephrops 3.6 kJ/g), fish 5.0 [J], rest (pelagic incl. krill, unidentified)
4.2 [J]. Group values: class intakes biomass-weighted over the covered members first, then divided by the model.

The ration is a rate of EATING. Three readings turn it into an encounter rate per searching fish-day:
  R1 parallel digestion (fish search while digesting, every meal met is taken): lambda = I
  R2 the engine's Holling (search stops while handling): lambda_j = I_j / (1 - sum_k h_k I_k), h the model's own
  R3 appetite gate (only stomachs below the refeeding fill search; Rindorf 2002 lab whiting ~40 % of a satiation
     meal): lambda = I / s, s between the share below 2.4 % BW (s40) and the empty share P0 (only empty fish search).
Model: the engine's lambda at the field spread and START densities in the same quarter's months (model_encounter.json).
Factor = field lambda / model lambda. Prey density at the hauls is unmeasured: the denominator is a transfer [J].
Usage: python3 -I field_encounter.py <fish.csv> <fish_records.csv> <model_encounter.json> <common.py dir>
"""
import sys, csv, json, collections, importlib.util
import numpy as np
fish_csv, rec_csv, model_json, common_dir = sys.argv[1:5]
spec = importlib.util.spec_from_file_location('common', common_dir + '/common.py')
common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)

GROUP = {'cod': 'benthivorous_fish', 'haddock': 'benthivorous_fish', 'plaice': 'benthivorous_fish',
         'whiting': 'whiting', 'mackerel': 'mackerel'}
SHARE = {'haddock': 0.386, 'cod': 0.314, 'long_rough_dab': 0.126, 'dab': 0.045, 'plaice': 0.038, 'witch': 0.017}
CLASS = {'benthic_infauna': 'bed', 'mobile_epifauna': 'bed', 'norway_lobster': 'bed', 'planktivorous_fish': 'fish',
         'whiting': 'fish', 'benthivorous_fish': 'fish', 'mackerel': 'fish', 'krill': 'rest', 'zooplankton': 'rest'}
REFEED = 2.4  # % BW: 0.4 x a 6 % BW satiation meal [J]

model = json.load(open(model_json))


def model_q(gid, q):
    ms = [str(m) for m in range(3 * (q - 1), 3 * q)]
    lam = collections.defaultdict(float); hw = collections.defaultdict(float)
    for m in ms:
        d = model[gid][m]
        for p, l, h in zip(d['prey'], d['lam_per_day'], d['h']):
            lam[CLASS[p]] += l / 3; hw[CLASS[p]] += l * h / 3
    h = {c: hw[c] / lam[c] for c in lam if lam[c] > 0}
    return dict(lam), h


# composition (content mass shares) per species x quarter
comp = collections.defaultdict(lambda: collections.Counter())
bedE = collections.defaultdict(lambda: collections.Counter())
for r in csv.DictReader(open(rec_csv)):
    try:
        kq = (r['sp'], int(r['Q']))
        for col, e in (('poly', 2.6), ('moll', 2.6), ('echi', 2.6), ('crus_s', 2.6), ('other_inv', 2.6),
                       ('shrimp', 3.75), ('crab', 3.75), ('nephrops', 3.6)):
            v = float(r[col] or 0); bedE[kq]['m'] += v; bedE[kq]['e'] += v * e
    except ValueError:
        pass
    try:
        tot = float(r['total_food'] or 0); bed = float(r['bed'] or 0); fp = float(r['fish_prey'] or 0)
    except ValueError:
        continue
    if tot <= 0:
        continue
    k = (r['sp'], int(r['Q']))
    comp[k]['bed'] += bed; comp[k]['fish'] += fp; comp[k]['rest'] += max(tot - bed - fp, 0.0)

E_BED = {k: v['e'] / v['m'] for k, v in bedE.items() if v['m'] > 0}
fish = collections.defaultdict(list)
for r in csv.DictReader(open(fish_csv)):
    if r['region'] == 'Baltic' or r['species'] not in GROUP or r['status'] == 'regurg':
        continue
    fish[(r['species'], int(r['quarter']))].append(r)

res = {}
print(f"{'stratum':14s} {'n':>5s} {'P0':>5s} {'s40':>5s} {'I %BW/d':>8s}  comp bed/fish/rest   | model lambda %BW/d "
      f"bed/fish/rest = total | factor R1  R2  R3(s40..P0)")
for (sp, q), rows in sorted(fish.items()):
    st = [r['status'] for r in rows]
    n = len(rows); n_e = st.count('empty')
    if n < 40 or n_e == 0 and sp != 'mackerel':
        continue
    P0 = n_e / n
    fw = [r for r in rows if r['status'] == 'fed_w']
    L = np.array([float(r['L_cm']) for r in fw]); W = np.array([float(r['W']) for r in fw])
    T = np.array([float(r['T']) for r in fw]); S = np.array([float(r['prey_g']) for r in fw])
    pct = np.array([float(r['pct_bw']) if r['status'] == 'fed_w' else (0.0 if r['status'] == 'empty' else np.nan)
                    for r in rows])
    ok = ~np.isnan(pct)
    s40 = float(np.mean(pct[ok] < REFEED))  # unweighed fed fish masked (s40 bug fixed)
    c = comp.get((sp, q)); tot = sum(c.values()) if c else 0
    sh = {k: c[k] / tot for k in ('bed', 'fish', 'rest')} if tot else {'bed': 1/3, 'fish': 1/3, 'rest': 1/3}
    E = {'bed': E_BED[(sp, q)] if (sp, q) in E_BED else 3.0, 'fish': 5.0, 'rest': 4.2}
    Ij = {}
    for k in sh:  # t/t/d
        rp = common.r_prime(sp, L, T) * (E[k] / common.GER[sp][3]) ** -0.85
        Ij[k] = (1 - P0) * sh[k] * float(np.mean(24 * rp * np.sqrt(S) / W))
    I = 100 * sum(Ij.values())
    lam_m, h_m = model_q(GROUP[sp], q)
    tpd = model[GROUP[sp]]['0']['ticks_per_day']
    load = sum(h_m.get(k, 0) * Ij[k] / tpd for k in Ij)
    lam_tot_m = sum(lam_m.values())
    R1 = (I / 100) / lam_tot_m
    R2 = (I / 100) / (1 - load) / lam_tot_m if load < 1 else float('inf')
    R3 = ((I / 100) / s40 / lam_tot_m, (I / 100) / max(P0, 1e-9) / lam_tot_m)
    per = {k: (Ij[k] / lam_m[k] if lam_m.get(k, 0) > 0 else float('nan')) for k in Ij}
    res[f'{sp} Q{q}'] = dict(n=n, P0=P0, s40=s40, I=I, comp=sh, model=lam_m, R1=R1, R2=R2, R3=R3, per_class=per,
                             load=load, Ij=Ij, Ebed=E['bed'])
    print(f"{sp+' Q'+str(q):14s} {n:5d} {P0:5.2f} {s40:5.2f} {I:8.3f}  {sh['bed']:.2f}/{sh['fish']:.2f}/{sh['rest']:.2f}"
          f"   | {100*lam_m.get('bed',0):6.1f}/{100*lam_m.get('fish',0):5.1f}/{100*lam_m.get('rest',0):5.1f} = "
          f"{100*lam_tot_m:6.1f} | {R1:.4f} {R2:.4f} {R3[0]:.4f}..{R3[1]:.4f}  (engine load hI {load:.2f}; bed E {E['bed']:.2f})")
    print(f"{'':14s} per class R1 (field I_j / model lambda_j): " +
          ', '.join(f"{k} {v:.4f}" for k, v in per.items()))

print("\nBenthivores: class intakes biomass-weighted over the covered members (haddock 0.386, cod 0.314, plaice 0.038),"
      " then divided by the model's class encounter; R2 on the weighted intake.")
for q in (1, 3, 4):
    mem = [(sp, SHARE[sp]) for sp in ('cod', 'haddock', 'plaice') if f'{sp} Q{q}' in res]
    wsum = sum(w for _, w in mem)
    Ig = {k: sum(res[f'{sp} Q{q}']['Ij'][k] * w for sp, w in mem) / wsum for k in ('bed', 'fish', 'rest')}
    lam_m, h_m = model_q('benthivorous_fish', q)
    tpd = model['benthivorous_fish']['0']['ticks_per_day']
    load = sum(h_m[k] * Ig[k] / tpd for k in Ig)
    tot_f = sum(Ig.values()); tot_m = sum(lam_m.values())
    r3lo = sum(res[f'{sp} Q{q}']['I'] / 100 / res[f'{sp} Q{q}']['s40'] * w for sp, w in mem) / wsum / tot_m
    r3hi = sum(res[f'{sp} Q{q}']['I'] / 100 / res[f'{sp} Q{q}']['P0'] * w for sp, w in mem) / wsum / tot_m
    r2 = tot_f / (1 - load) / tot_m if load < 1 else float('inf')
    print(f"  Q{q} [{', '.join(sp for sp, _ in mem)}; coverage {wsum:.2f}] intake {100*tot_f:.2f} % BW/d "
          f"(bed {100*Ig['bed']:.2f}, fish {100*Ig['fish']:.2f}, rest {100*Ig['rest']:.2f}); engine load hI {load:.2f}")
    print(f"     R1 {tot_f/tot_m:.4f} (1/{tot_m/tot_f:.0f}); R2 {r2:.4f} (1/{1/r2:.0f}); R3 {r3lo:.4f}..{r3hi:.4f} "
          f"(1/{1/r3lo:.0f}..1/{1/r3hi:.0f}); per class R1: " +
          ', '.join(f"{k} {Ig[k]/lam_m[k]:.4f} (1/{lam_m[k]/Ig[k]:.0f})" for k in Ig))
json.dump(res, open(model_json.replace('model_encounter.json', 'field_encounter.json'), 'w'), indent=1, default=str)

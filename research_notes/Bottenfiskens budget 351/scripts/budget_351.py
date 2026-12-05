"""Benthivore energy budget at the field ration: null test, collapse, vintage of the Q/B 4.46 closure,
independent comparison and one-at-a-time evidence ranges (2026-12-04, section 351 investigation).

Library values only (read from fgconfig/fg_library.yaml), literature values typed in with their source
(evidence.md item numbers). No model run, nothing fitted: no row below is a candidate value.
Per tonne of benthivores per year, MJ. "assimilated" = prey energy x assimilation_factor (the
metabolisable-type A of Ecopath / Jones 1978, so field respiration R = A - P contains SDA);
"kept" = assimilated - SDA (what the engine puts in the reserve).

Usage (repo root): python3 "research_notes/Bottenfiskens budget 351/scripts/budget_351.py" [LIB]
"""
import os, sys
import yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
from lib.world import energy_balance as eb          # read-only helpers, the engine's own conventions

LIB = sys.argv[1] if len(sys.argv) > 1 else 'fgconfig/fg_library.yaml'
L = yaml.safe_load(open(LIB)); SP = L['species_definitions']; IT = L['interaction_definitions']
MAN = yaml.safe_load(open('mareld2.yaml', encoding='utf-8-sig'))
meta = MAN['project_metadata']; AREA = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
DENS = {}
for v in MAN.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                DENS[e['group_id']] = float(e['inference_initial_biomass']) / AREA

G = 'benthivorous_fish'; S = SP[G]
TPY = 1460.0
QB = 4.46                                    # FIELD_QB, the 223.9/223.10 closure
RM = float(S['resting_metabolism']) * TPY    # annual-mean q10 multiplier is 1.000 (cost_vs_ration.py)
FC = float(S['feeding_cost']); C = eb.growth_cost(S); SDA_F = eb.sda_fraction(S)
P = float(S['somatic_production']); EC = float(S['energy_content']); ME = float(S['max_energy_reserve'])
FILL = float(S['growth_reference_fill'])
GAM = sum(float(x['share']) * float(x['gamete_energy']) for x in S.get('spawning') or [])
E_T = EC + FILL * ME                         # energy in a new tonne (structure + its reserve) at the field fill


def booked_diet(ae_add=0.0, e_scale=None):
    rows = []
    for k, d in IT.items():
        p, _, prey = k.partition('_preys_on_')
        if p != G or not d.get('preys_on'):
            continue
        m2 = float(d.get('predation_mortality', 0) or 0)
        if m2 <= 0 or prey not in DENS:
            continue
        e = eb.prey_energy(SP[prey]) * ((e_scale or {}).get(prey, 1.0))
        ae = min(1.0, float(d.get('assimilation_factor', 1.0) or 1.0) + ae_add)
        rows.append((prey, m2 * DENS[prey], e, ae))
    flow = sum(r[1] for r in rows)
    gross = sum(r[1] * r[2] for r in rows) / flow
    assim = sum(r[1] * r[2] * r[3] for r in rows) / flow
    return rows, flow, gross, assim


rows, flow, GROSS, ASSIM = booked_diet()
SDA_T = SDA_F * GROSS                         # SDA per tonne of food
KEPT = ASSIM - SDA_T
out = []
pr = out.append
pr('== Library (benthivorous_fish) ==')
pr(f'RM {RM:.0f} (3.33 x 1460), feeding_cost {FC}, c {C}, sda {SDA_F}, P {P}, ec {EC}, ME {ME}, fill {FILL}, '
   f'tonne energy E_t = ec + s ME = {E_T:.0f}, gametes {GAM:.0f}')
pr('Booked diet (M2 x B at the manifest start densities; prey energy as energy_gain_mat):')
for prey, f, e, ae in rows:
    pr(f'  {prey:22s} mass share {f / flow:5.3f}  E {e:6.0f}  AE {ae:.2f}')
pr(f'  per tonne of food: gross {GROSS:.0f}, assimilated {ASSIM:.0f} (AE {ASSIM / GROSS:.3f}), SDA {SDA_T:.0f}, '
   f'kept {KEPT:.0f} (kept/gross {KEPT / GROSS:.3f})')

# 1. Null test: reproduce cost_vs_ration.py
income = QB * KEPT; cost = RM * FC; growth = P * (1 + C) * E_T; need = cost + growth + GAM
pr('\n== 1. Null test (must reproduce cost_vs_ration.py: income 9800, cost 4959, growth 5898, gam 181, 1.13) ==')
pr(f'income {income:.0f}  cost {cost:.0f}  growth {growth:.0f} (of it synthesis c P E_t {C * P * E_T:.0f}, '
   f'deposited P E_t {P * E_T:.0f})  gametes {GAM:.0f}  need {need:.0f}  need/income {need / income:.3f}')

# 2. Collapse: feeding_cost was derived (267.3) as (FMR - SDA_267 - c P E_t) / RM
FMR = 8891.0                                  # group otolith FMR, Faltmetabolism note (7 922-9 979)
SDA_267 = 0.10 * 4.46 * 3440                  # 267.3 used the booked diet's gross 3440 at the time
fc_267 = (FMR - SDA_267 - C * P * E_T) / RM
pr('\n== 2. Collapse of the cost side (section 267.3 derivation) ==')
pr(f'feeding_cost re-derived = (FMR {FMR:.0f} - SDA {SDA_267:.0f} - c P E_t {C * P * E_T:.0f}) / RM {RM:.0f} '
   f'= {fc_267:.4f} (library {FC}; rounding costs {(FC - fc_267) * RM:+.0f} MJ)')
need_collapsed = FMR - SDA_267 + P * E_T + GAM
pr(f'need = FC RM + (1 + c) P E_t + gam = FMR - SDA + P E_t + gam = {FMR:.0f} - {SDA_267:.0f} + {P * E_T:.0f} + '
   f'{GAM:.0f} = {need_collapsed:.0f}  (library need {need:.0f})')
pr('So RM, feeding_cost and c do not enter the total at the field ration; they split FMR. Only FMR, P, E_t, '
   'gametes (need) and Q/B, diet energy, AE (income) do. SDA enters both sides.')
pr('c rows (need/income):')
for c in (0.0, 0.46, 0.69, 1.01):
    fc_re = (FMR - SDA_267 - c * P * E_T) / RM
    n_re = fc_re * RM + P * (1 + c) * E_T + GAM
    n_alone = FC * RM + P * (1 + c) * E_T + GAM
    pr(f'  c {c:4.2f}: feeding_cost re-derived {fc_re:5.2f} -> {n_re / income:.3f};  c changed ALONE (fc 1.02 kept) '
       f'-> {n_alone / income:.3f}')
pr(f'  activity floor: feeding_cost >= 1 (routine RM) needs c <= {(FMR - SDA_267 - RM) / (P * E_T):.2f} at the '
   f'central FMR, <= {(7922 - SDA_267 - RM) / (P * E_T):.2f} at the low FMR 7 922, <= '
   f'{(9979 - SDA_267 - RM) / (P * E_T):.2f} at the high 9 979')
pr(f'need/income in assimilated terms (SDA added back on both sides): '
   f'{(FMR + P * E_T + GAM) / (QB * ASSIM):.3f}; in kept terms {need_collapsed / income:.3f}')

# 3. Vintage of the comparison Q/B: the 223.10 closure and its inputs then vs the library's now
pr('\n== 3. The Q/B 4.46 closure: its inputs then vs the library now (assimilated MJ/t/yr) ==')
A223 = 4.46 * 2472                            # 223.10: 4.2 x 2623 ~ 11 000 assimilated, on 2472 per t of food
then = dict(FMR=8200.0, P=0.64, Et=4500.0, gam=0.0, a=2472.0)
pr(f'223.10: Q/B 4.46 x 2472 assimilated/t = {A223:.0f} (stated "~11 000" = FMR 8 200 + P 0.64 x 4 500 = '
   f'{8200 + 0.64 * 4500:.0f})')
req = lambda d: d['FMR'] + d['P'] * d['Et'] + d['gam']
steps = [('closure as built (FMR 8200, P 0.64 x 4500)', {}),
         ('FMR 8 200 -> 8 891 (otolith, section 267)', dict(FMR=FMR)),
         ('P 0.64 (stock Z) -> 0.74 (box, section 250)', dict(P=P)),
         ('E_t 4 500 whole body -> 4 716 (lean + 0.62 ME, 223.10/340)', dict(Et=E_T)),
         ('gametes 0 -> 181 (section 279)', dict(gam=GAM)),
         ('diet: 2 472 -> %.0f assimilated per t of food (booked diet now)' % ASSIM, dict(a=ASSIM))]
d = dict(then)
for lab, ch in steps:
    d.update(ch)
    r = req(d); qb_close = r / d['a']
    pr(f'  {lab:62s} requirement {r:6.0f}  closing Q/B {qb_close:.3f}  ratio to 4.46 {qb_close / 4.46:.3f}')
pr(f'  -> in kept terms (engine: SDA {SDA_F} of gross netted on both sides) the same requirement gives '
   f'{(req(d) - SDA_T * QB) / (QB * KEPT):.3f} (cost_vs_ration 1.13)')

# 4. Independent test: bottom-up requirement vs measured rations, in energy
pr('\n== 4. Independent comparison: bottom-up (FMR + P E_t + gam) vs measured consumption ==')
need_A = FMR + P * E_T + GAM
pr(f'bottom-up assimilated requirement {need_A:.0f} -> gross {need_A / (ASSIM / GROSS):.0f} at the booked AE '
   f'{ASSIM / GROSS:.3f}; Q/B on the booked diet {need_A / ASSIM:.2f}')
for fmr in (7922, 8891, 9979):
    for p in (0.62, 0.74):
        r = fmr + p * E_T + GAM
        pr(f'  FMR {fmr} P {p}: Q/B required on the booked diet {r / ASSIM:.2f}')
pr('Measured / published consumption (mass Q/B; converted at the booked diet gross %.0f unless stated):' % GROSS)
meas = [('pooled EcoBase/Greenstreet/FishBase, biomass-weighted', 3.48, '2.47-4.71'),
        ('SMS evacuation cod 4.57 + haddock 2.84 (gadoid 70 %)', (0.314 * 4.57 + 0.386 * 2.84) / 0.70, ''),
        ('Greenstreet 1997 rations x 365: cod / haddock 5.26 / 4.75', (0.314 * 5.26 + 0.386 * 4.75) / 0.70, ''),
        ('Greenstreet 1997 flatfish guild 1.47 %BW/d', 5.37, ''),
        ('Mackinson & Daskalov 2007 adults haddock 4.4 / cod 3.5', (0.314 * 3.5 + 0.386 * 4.4) / 0.70, '')]
for lab, q, rng in meas:
    pr(f'  {lab:60s} Q/B {q:4.2f} {rng:10s} gross {q * GROSS:6.0f}  share of bottom-up gross '
       f'{q * GROSS / (need_A / (ASSIM / GROSS)):.2f}')
# Jones 1978 haddock: own prey energy 0.6 kcal/g (Hertling), continuous evacuation (E8)
for w, kcal in ((250, 1218), (450, 1572), (600, 2352)):
    g = kcal * 4.184 / (w / 1000.0)           # kJ per kg = MJ per t, gross
    pr(f'  Jones 1978 haddock {w} g: intake {kcal} kcal/yr -> gross {g:6.0f} MJ/t/yr (mass Q/B {kcal / 0.6 / w:.1f} '
       f'at 2.51 kJ/g); x0.61 single-meal {0.61 * g:6.0f}')

# 5. One-at-a-time: each term over its own evidence range (need/income at the field ration, kept terms)
pr('\n== 5. Each term over its own evidence range (others at the library), need/income; gap = 1.13 - 1 ==')
base = need_collapsed / income


def ratio(fmr=FMR, p=P, et=E_T, gam=GAM, qb=QB, ae_add=0.0, e_scale=None, sda=SDA_F):
    _, _, gr, asm = booked_diet(ae_add, e_scale)
    sda_need = 0.10 * 4.46 * 3440 * (sda / 0.10)   # feeding_cost re-derived with this SDA share
    n = fmr - sda_need + p * et + gam
    inc = qb * (asm - sda * gr)
    return n / inc


lever = [('FMR low 7 922 (otolith, low case)', dict(fmr=7922)), ('FMR high 9 979', dict(fmr=9979)),
         ('FMR 8 200 (223.9 judged central)', dict(fmr=8200)),
         ('FMR plaice/witch otolith face value for all flatfish (~8 480)', dict(fmr=8480)),
         ('P 0.62: flatfish (0.30 of B) at plaice adult 0.34', dict(p=0.70 * 0.74 + 0.30 * 0.34)),
         ('P 0.64: stock Z (the closure\'s own)', dict(p=0.64)),
         ('P 0.52: haddock 217-362 g, Jones 1978 0.43-0.61 mid, whole group', dict(p=0.52)),
         ('P 1.1: SMS-basis box J/B 0.4-0.7 (low end)', dict(p=1.1)),
         ('E_t 4 486: weighted whole body (223.10 table)', dict(et=4486)),
         ('E_t 4 200: small gadoid whole body (Lawson 1998)', dict(et=4200)),
         ('E_t 4 750: cod whole body', dict(et=4750)),
         ('gametes 97 (low)', dict(gam=97)), ('gametes 322 (high)', dict(gam=322)),
         ('SDA 0.13 (cod at satiation, 7 C), fc re-derived', dict(sda=0.13)),
         ('SDA 0.06 (cod 2 C / halibut small meals), fc re-derived', dict(sda=0.06)),
         ('AE +0.05 on every pair (fish 0.85, infauna 0.75)', dict(ae_add=0.05)),
         ('infauna E 3 300 (top of 1 900-3 300)', dict(e_scale={'benthic_infauna': 3300 / 2600})),
         ('infauna E 1 900', dict(e_scale={'benthic_infauna': 1900 / 2600})),
         ('comparison Q/B 3.48 (pooled published)', dict(qb=3.48)),
         ('comparison Q/B 3.6 (SMS gadoids)', dict(qb=3.6)),
         ('comparison Q/B 4.94 (223.9 closure redone, Faltmetabolism note)', dict(qb=4.94)),
         ('comparison Q/B 5.0 (Greenstreet gadoids)', dict(qb=(0.314 * 5.26 + 0.386 * 4.75) / 0.70))]
pr(f'  {"library (collapsed form)":62s} {base:.3f}')
for lab, kw in lever:
    r = ratio(**kw)
    pr(f'  {lab:62s} {r:.3f}   share of the gap closed {(base - r) / (base - 1):+.2f}')
pr('A share of the gap is arithmetic on one term with the others fixed; it is not a candidate value.')
txt = '\n'.join(out)
print(txt)
open('research_notes/Bottenfiskens budget 351/tables/budget_351_stdout.txt', 'w').write(txt + '\n')

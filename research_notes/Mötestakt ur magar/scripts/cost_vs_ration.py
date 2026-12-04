"""Does each reserve-room DM's MODEL energy budget fit inside its FIELD ration? (2026-12-04, user: "gör kontrollen av
kostnad mot fältranson"). Library values only, no model run, nothing fitted.

Per tonne per year, ME (= energy the engine keeps: prey energy x (pair assimilation_factor - sda_fraction)):
  income  = field ration x the booked diet's kept energy per tonne (booked shares M2_j x B_j at the start densities,
            prey energy at its reserve reference fill, as energy_gain_mat): fish Q/B (FIELD_QB; mackerel 4.99 per
            tonne present, section 340), mammals the 346 / 348 gross targets / the booked diet's gross energy;
  cost    = resting_metabolism x the annual-mean metabolism q10 multiplier (layer, ticks) x 1460 x the action cost:
            feeding_cost (every tick eating: the field activity the feeding_cost was derived as) and, as a floor,
            resting (resting_cost 1); seals add the time ashore (section 324);
  growth  = somatic_production P x the price of a tonne at the growth reference fill s: (1 + c)(ec + s ME)
            (a new tonne carries the group's reserve, or the fill falls);
  gametes = sum of spawning share x gamete_energy (SMS P is net of the spawning loss, section 279).
Prints need / income and the activity multiplier that would close the budget at the field ration, against the
library feeding_cost.
Usage (repo root): python3 "research_notes/Mötestakt ur magar/scripts/cost_vs_ration.py" [LIB]"""
import os, sys
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
from lib.diagnostics.field_diet import FIELD_QB
from lib.world import energy_balance as eb, temperature as tp

LIB = sys.argv[1] if len(sys.argv) > 1 else 'fgconfig/fg_library.yaml'
L = yaml.safe_load(open(LIB)); SP = L['species_definitions']; IT = L['interaction_definitions']
MAN = yaml.safe_load(open('mareld2.yaml', encoding='utf-8-sig'))
TEMP = tp.parse_settings(MAN)
meta = MAN['project_metadata']; area = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
DENS = {}
for v in MAN.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                DENS[e['group_id']] = float(e['inference_initial_biomass']) / area


def q10_mean(g):
    st = tp.species_settings(SP[g])
    layer = TEMP['group_layers'].get(g) if TEMP else None
    if st is None or layer is None:
        return 1.0
    return float(tp.metabolism_multiplier(TEMP['layers'][layer], 6, *st).mean())


def booked(g):
    sda = eb.sda_fraction(SP[g]); rows = []
    for k, d in IT.items():
        p, _, prey = k.partition('_preys_on_')
        if p != g or not d.get('preys_on'):
            continue
        m2 = float(d.get('predation_mortality', 0) or 0)
        if m2 <= 0 or prey not in DENS:
            continue
        e = eb.prey_energy(SP[prey]); assim = min(1.0, max(0.0, float(d.get('assimilation_factor', 1.0) or 1.0)))
        rows.append((prey, m2 * DENS[prey], e, eb.net_assimilation(assim, sda)))
    flow = sum(r[1] for r in rows)
    gross = sum(r[1] * r[2] for r in rows) / flow
    kept = sum(r[1] * r[2] * r[3] for r in rows) / flow
    return gross, kept


QB = {g: FIELD_QB[g][0] for g in ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish']}
QB['mackerel'] = 4.99
GROSS_TARGET = {'seals': 0.30 / 0.87 / 0.8 * 365e3, 'porpoises': 17 / 0.040 * 365}
print(f"{'group':18s} {'ration':>7s} {'income':>7s} | {'cost eat':>8s} {'growth':>7s} {'gamete':>6s} {'need':>7s} "
      f"{'need/inc':>8s} | {'rest only':>9s} | {'fc lib':>6s} {'fc closing':>10s}")
for g in ['planktivorous_fish', 'benthivorous_fish', 'whiting', 'predatory_fish', 'mackerel', 'seals', 'porpoises']:
    s = SP[g]; gross, kept = booked(g)
    ration_t = QB[g] if g in QB else GROSS_TARGET[g] / gross
    income = ration_t * kept
    rm = float(s['resting_metabolism']) * q10_mean(g) * 1460.0
    fc = float(s.get('feeding_cost', 1.0) or 1.0); rc = float(s.get('resting_cost', 1.0) or 1.0)
    h = float(s.get('ashore_share', 0) or 0); ashore = rm * rc * h / (1 - h) if h else 0.0
    cost_eat = rm * fc + ashore; cost_rest = rm * rc + ashore
    P = float(s.get('somatic_production', 0) or 0)
    if not P and s.get('r_max'):
        P = float(s['r_max'])                     # mammals: net growth r_max (no measured P)
    me = float(s['max_energy_reserve']); ec = float(s['energy_content'])
    fill = s.get('growth_reference_fill') or 0.7
    growth = P * (1 + eb.growth_cost(s)) * (ec + float(fill) * me)
    gam = sum(float(x['share']) * float(x['gamete_energy']) for x in (s.get('spawning') or []))
    need = cost_eat + growth + gam
    fc_close = (income - growth - gam - ashore) / rm
    print(f"{g:18s} {ration_t:7.2f} {income:7.0f} | {cost_eat:8.0f} {growth:7.0f} {gam:6.0f} {need:7.0f} "
          f"{need / income:8.2f} | {(cost_rest + growth + gam) / income:9.2f} | {fc:6.2f} {fc_close:10.2f}"
          f"   (q10 mean {q10_mean(g):.3f}, P {P}, fill {fill}, c {eb.growth_cost(s)}, kept/gross {kept / gross:.2f})")

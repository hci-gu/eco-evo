"""Section 353: the benthivores' paper budget under copy P (each booked pair's potential = the predator's ration x its
booked share), per variant: implied M2 on the benthivores per predator = ration_t x share x B_pred / B_benth, and the
implied M2 the whiting / porpoises put on their other prey. Reads runs/<v>/perpair.log's target lines.
Usage: python3 paper_budget.py RUNS_DIR"""
import os, re, sys, yaml
ROOT = '/home/simon/eco-evo'; R = sys.argv[1]
man = yaml.safe_load(open(os.path.join(ROOT, 'mareld2.yaml'), encoding='utf-8-sig'))
meta = man['project_metadata']; area = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
B = {}
for v in man.values():
    if isinstance(v, list):
        for e in v:
            if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                B[e['group_id']] = float(e['inference_initial_biomass']) / area
AB = {'plankt': 'planktivorous_fish', 'benthi': 'benthivorous_fish', 'mobile': 'mobile_epifauna', 'zoopla': 'zooplankton',
      'krill': 'krill', 'whitin': 'whiting', 'predat': 'predatory_fish', 'macker': 'mackerel', 'norway': 'norway_lobster'}
# Benthivore terms other than predation (library, stage-weighted at the start J/B 0.153): P, import, M1, emigration, F
jb = 0.153; P = 0.74; I = 0.269 / B['benthivorous_fish']
M1 = 0.643 * jb + 0.303 * (1 - jb); E = 1.1 * jb + 0.17 * (1 - jb); F = 0.17
print(f"benthivores: P {P:.3f} + import {I:.3f} - M1 {M1:.3f} - emigration {E:.3f} = {P + I - M1 - E:+.3f} before predation; F {F}")
for v in sorted(os.listdir(R)):
    log = os.path.join(R, v, 'perpair.log')
    if not os.path.exists(log):
        continue
    rows = {}
    for l in open(log):
        m = re.match(r'(\w+)\s+target\s+\d+ MJ =\s+([\d.]+) t/t/yr.*shares (.*)$', l)
        if m:
            keys = m.group(3).split()[0::2]
            sh = dict(zip(m.group(3).split()[0::2], map(float, m.group(3).split()[1::2])))
            own = m.group(1) == 'benthivorous_fish'
            rows[m.group(1)] = (float(m.group(2)), {('benthic_infauna' if own and k == 'benthi' else AB[k]): s for k, s in sh.items()})
    m2 = {g: r * s.get("benthivorous_fish", 0) * B[g] / B["benthivorous_fish"] for g, (r, s) in rows.items()
          if g != "benthivorous_fish"}   # its own "benthi" share is the infauna
    tot = sum(m2.values())
    print(f"== {v}: implied M2 on benthivores " + ' '.join(f"{g[:6]} {x:.4f}" for g, x in m2.items() if x > 0)
          + f" = {tot:.3f}; net unfished {P + I - M1 - E - tot:+.3f}, fished {P + I - M1 - E - tot - F:+.3f}")
    for g in ('whiting', 'porpoises'):
        r, s = rows[g]
        print(f"   {g} implied M2 on its prey: " + ' '.join(f"{p[:6]} {r * x * B[g] / B[p]:.4f}" for p, x in s.items()))

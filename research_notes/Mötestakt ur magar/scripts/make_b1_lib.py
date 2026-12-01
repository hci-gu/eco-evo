"""Library copy with B1 per-prey-class encounter factors on a (h unchanged). Usage: make_b1_lib.py OUT.yaml CORNER [g=scale,...]
scale multiplies every class factor of g (338 rerun: the class split kept, the level set so the T = 1 potential
meets 1.0x / 1.5x the field Q/B; test only).
Factors from resume 337 (research_notes/"Motestakt ur magar"): field encounter / model encounter per prey class.
Q1 corner: benthivores bed 1/679, fish 1/74, krill ('rest') 1/235; whiting bed 0.137, fish 0.19.
Q3 corner: benthivores bed 1/379, fish 1/36, krill 1/406 (cod, plaice); whiting bed 0.517, fish 0.257.
Whiting -> krill and -> zooplankton: the krill anchor 0.0099 ("Motesfaktorn per grupp"; not measured in 337) [J]."""
import sys, yaml
out, corner = sys.argv[1], sys.argv[2]
SCALE = {kv.split('=')[0]: float(kv.split('=')[1]) for kv in (sys.argv[3].split(',') if len(sys.argv) > 3 else [])}
BED = ('benthic_infauna', 'mobile_epifauna', 'norway_lobster')
FISH = ('planktivorous_fish', 'whiting', 'benthivorous_fish', 'mackerel')
F = {'Q1': {'benthivorous_fish': {'bed': 1/679, 'fish': 1/74, 'pel': 1/235},
            'whiting': {'bed': 0.137, 'fish': 0.19, 'pel': 0.0099}},
     'Q3': {'benthivorous_fish': {'bed': 1/379, 'fish': 1/36, 'pel': 1/406},
            'whiting': {'bed': 0.517, 'fish': 0.257, 'pel': 0.0099}}}[corner]
L = yaml.safe_load(open('/home/simon/eco-evo/fgconfig/fg_library.yaml'))
sp, it = L['species_definitions'], L['interaction_definitions']
for g, fac in F.items():
    for k, d in it.items():
        if not (k.startswith(g + '_preys_on_') and d.get('preys_on')):
            continue
        prey = k[len(g + '_preys_on_'):]
        cls = 'bed' if prey in BED else 'fish' if prey in FISH else 'pel'
        a = float(d.get('max_intake_rate', sp[g].get('max_intake_rate')))
        d['max_intake_rate'] = a * fac[cls] * SCALE.get(g, 1.0)
        print(f'  {k}: {cls} a {a:.4g} -> {d["max_intake_rate"]:.4g} (x{fac[cls] * SCALE.get(g, 1.0):.4g})')
yaml.safe_dump(L, open(out, 'w'), sort_keys=False, allow_unicode=True)

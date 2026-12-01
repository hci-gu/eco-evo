"""Section 340: write B1 + A into fgconfig/fg_library.yaml in place (comments kept).

B1: each fish pair's max_intake_rate x the calibrated factor (calibrate_b1.py; potential at T = 1, field spread,
start densities = field ration / active share). A: growth_reference_fill = the field mean fill per fish group.
Usage: python3 apply_b1_library.py LIBRARY.yaml"""
import re, sys
path = sys.argv[1]
F = {  # pair: (old a, factor, class note)
    'benthivorous_fish_preys_on_benthic_infauna': (0.0256, 0.028336, 'bed (337 Q1 split, bed 1/679 x s)'),
    'benthivorous_fish_preys_on_mobile_epifauna': (0.11, 0.028336, 'bed (337 Q1 split, bed 1/679 x s)'),
    'benthivorous_fish_preys_on_norway_lobster': (0.308, 0.028336, 'bed (337 Q1 split, bed 1/679 x s)'),
    'benthivorous_fish_preys_on_planktivorous_fish': (0.02939, 0.26, 'fish (337 Q1 split, fish 1/74 x s)'),
    'benthivorous_fish_preys_on_whiting': (0.0464, 0.26, 'fish (337 Q1 split, fish 1/74 x s)'),
    'benthivorous_fish_preys_on_krill': (0.0072, 0.081872, "pelagic (337 Q1 'rest' class 1/235 x s, [J]: rest = pelagic + unidentified)"),
    'whiting_preys_on_benthivorous_fish': (0.0413798, 0.45, 'one factor (337: bed ~ fish; no krill value)'),
    'whiting_preys_on_krill': (0.007007, 0.45, 'one factor (337: bed ~ fish; no krill value)'),
    'whiting_preys_on_mobile_epifauna': (0.0017864, 0.45, 'one factor (337: bed ~ fish; no krill value)'),
    'whiting_preys_on_planktivorous_fish': (0.0098945, 0.45, 'one factor (337: bed ~ fish; no krill value)'),
    'whiting_preys_on_zooplankton': (2.1252e-05, 0.45, 'one factor (337: bed ~ fish; no krill value)'),
    'planktivorous_fish_preys_on_krill': (0.0081, 0.12814, 'one factor (no class split measured) [J]'),
    'planktivorous_fish_preys_on_zooplankton': (0.004392, 0.12814, 'one factor (no class split measured) [J]'),
    'mackerel_preys_on_krill': (0.00398, 0.12663, 'one factor (no class split measured) [J]'),
    'mackerel_preys_on_planktivorous_fish': (0.04579, 0.12663, 'one factor (no class split measured) [J]'),
    'mackerel_preys_on_zooplankton': (0.00084, 0.12663, 'one factor (no class split measured) [J]'),
}
LEVEL = {'benthivorous_fish': 'potential 6.86 = field Q/B 4.46 / active share 0.65 (cod accelerometer, van der Knaap 2021; members [J])',
         'whiting': 'potential 6.46 = field Q/B 4.2 / active share 0.65 (cod value transferred [J])',
         'planktivorous_fish': 'potential 7.29 = field Q/B 6.2 / active share 0.851 (herring, sprat swim continuously 1.0; pout, blue whiting 0.65 [J])',
         'mackerel': 'presence-weighted potential 4.99 = energetic need of the field fat cycle per tonne present (user) / active share 1.0 (continuous swimmer)'}
FILL = {'planktivorous_fish': (0.69, 'start_fill mean over the set point growth window 15 Apr - 30 Aug'),
        'benthivorous_fish': (0.62, 'start_fill annual mean'), 'whiting': (0.56, 'start_fill annual mean'),
        'predatory_fish': (0.71, 'start_fill annual mean'),
        'mackerel': (0.71, 'outside_fill weighted by the presence season outside_season')}
lines = open(path).read().split('\n')
out, cur, done, sp = [], None, set(), None
for line in lines:
    m = re.match(r'^  ([a-z_]+):\s*$', line)
    if m:
        cur = m.group(1) if '_preys_on_' in m.group(1) else None
        sp = m.group(1) if m.group(1) in FILL else None
    if cur in F and re.match(r'^    max_intake_rate:', line):
        old, fac, note = F[cur]
        val = float(line.split(':', 1)[1])
        assert abs(val / old - 1) < 1e-9, (cur, val, old)
        g = cur.split('_preys_on_')[0]
        out.append(f'    # Section 340 (B1, user: activity-adjusted, all fish groups): a x {fac:g} - {note}; the level')
        out.append(f'    # sets the T = 1 potential at the field spread and start densities to {LEVEL[g]};')
        out.append(f'    # research_notes/"Motestakt ur magar" (o-umlaut), calibrate_b1.py. Was {old:g}.')
        out.append(f'    max_intake_rate: {old * fac:.6g}')
        done.add(cur); continue
    out.append(line)
    if sp in FILL and re.match(r'^    somatic_production:', line):
        f, why = FILL[sp]
        out.append(f'    # Section 340 (A, user): g pays P at the field mean fill, not at the ideal-conditions s* = 1')
        out.append(f'    # (resume 325.4 option A; the food binds since B1): {why}.')
        out.append(f'    growth_reference_fill: {f}')
        done.add(sp)
missing = (set(F) | set(FILL)) - done
assert not missing, missing
open(path, 'w').write('\n'.join(out))
print('edited', len(done), 'entries')

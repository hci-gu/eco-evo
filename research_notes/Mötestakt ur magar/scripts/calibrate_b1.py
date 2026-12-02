"""SUPERSEDED by section 346 (calibrate_rule346.py: one rule, field ration per day in MJ, a = min(chain a, B1 a));
kept as the record of sections 340-345.
Section 340: B1 level per fish group, activity-adjusted (user). Scale s per group so that the engine potential
(budget_gate 298: T = 1, field spread, start densities, annual mean; potential_lib.py) equals
field ration / active share:
  benthivores 4.46 / 0.65, whiting 4.2 / 0.65 (cod accelerometer, van der Knaap 2021; members transferred [J]),
  planktivores 6.2 / 0.851 (herring, sprat swim continuously 1.0 (0.575); pout, blue whiting 0.65 [J] (0.425)),
  mackerel 4.99 / 1.0 (energetic need of the field fat cycle per tonne PRESENT, user 2026-12-01; continuous
  swimmer; its potential weighted by the presence season outside_season),
  water column 2.83 / 0.684 = 4.14 vs base potential 4.00 (0.97): unchanged (no a is raised).
Class split (relative factors, x s): benthivores 337 Q1 group (bed 1/679, fish 1/74, krill 1/235); whiting,
planktivores, mackerel one factor. No a is raised above the library: whiting's 337 split (bed 0.137, fish 0.19)
with the krill anchor 0.0099 raised its fish pairs x2.1 and epifauna x1.5 at its level (base potential only 1.16x
the target), against the 296 measured-a anchor; 337 shows bed ~ fish for whiting and no krill value, so one factor.
Usage: python3 calibrate_b1.py OUT_DIR   (writes OUT_DIR/lib_b1.yaml and prints the factors per pair)."""
import os, re, subprocess, sys, math, yaml
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LIB = '/home/simon/eco-evo/fgconfig/fg_library.yaml'
HERE = os.path.dirname(os.path.abspath(__file__))
BED = ('benthic_infauna', 'mobile_epifauna', 'norway_lobster')
FISH = ('planktivorous_fish', 'whiting', 'benthivorous_fish', 'mackerel')
REL = {'benthivorous_fish': {'bed': 1/679, 'fish': 1/74, 'pel': 1/235},
       'whiting': {'bed': 1.0, 'fish': 1.0, 'pel': 1.0},
       'planktivorous_fish': {'bed': 1.0, 'fish': 1.0, 'pel': 1.0},
       'mackerel': {'bed': 1.0, 'fish': 1.0, 'pel': 1.0}}
TARGET = {'benthivorous_fish': 4.46 / 0.65, 'whiting': 4.2 / 0.65, 'planktivorous_fish': 6.2 / 0.851,
          'mackerel': 4.99 / 1.0}
s = {'benthivorous_fish': 19.28, 'whiting': 0.451, 'planktivorous_fish': 0.1282, 'mackerel': 0.1}


def factors(scale):
    L = yaml.safe_load(open(LIB)); it = L['interaction_definitions']; out = {}
    for k, d in it.items():
        g, _, prey = k.partition('_preys_on_')
        if g not in REL or not d.get('preys_on'):
            continue
        cls = 'bed' if prey in BED else 'fish' if prey in FISH else 'pel'
        f = REL[g][cls] * scale[g]
        out[k] = (float(d['max_intake_rate']), f)
        d['max_intake_rate'] = float(d['max_intake_rate']) * f
    path = os.path.join(OUT, 'lib_b1.yaml'); yaml.safe_dump(L, open(path, 'w'), sort_keys=False, allow_unicode=True)
    return path, out


PRESENCE = yaml.safe_load(open(LIB))['species_definitions']['mackerel']['outside_season']


def potential(path):
    """Annual potential per group; mackerel's weighted by its presence season (4.99 is per tonne PRESENT)."""
    r = subprocess.run([sys.executable, os.path.join(HERE, 'potential_lib.py'), path], capture_output=True, text=True)
    pot = {}
    for line in r.stdout.splitlines():
        m = re.match(r'(\w+)\s+potential t/t/yr annual ([0-9.]+); months (.*)', line)
        if not m:
            continue
        months = [float(x) for x in m.group(3).split()]
        if m.group(1) == 'mackerel':
            pot['mackerel'] = sum(p * w for p, w in zip(months, PRESENCE)) / sum(PRESENCE)
        else:
            pot[m.group(1)] = float(m.group(2))
    return pot


hist = {g: [] for g in s}
for it in range(8):
    path, fac = factors(s)
    pot = potential(path)
    print(f'iter {it}: ' + ', '.join(f'{g} s {s[g]:.4g} pot {pot[g]:.3f} / {TARGET[g]:.3f}' for g in s), flush=True)
    if all(abs(pot[g] / TARGET[g] - 1) < 0.005 for g in s):
        break
    for g in s:
        hist[g].append((math.log(s[g]), math.log(pot[g])))
        if len(hist[g]) >= 2:
            (x0, y0), (x1, y1) = hist[g][-2:]
            slope = (y1 - y0) / (x1 - x0) if x1 != x0 else 0.5
            slope = min(max(slope, 0.02), 1.0)
        else:
            slope = 0.5
        s[g] = math.exp(math.log(s[g]) + (math.log(TARGET[g]) - math.log(pot[g])) / slope)
print('final scales', s)
print('base potential (fg_library): ' + str(potential(LIB)))
for k, (a0, f) in sorted(fac.items()):
    print(f'  {k}: a {a0:.6g} x {f:.5g} = {a0 * f:.6g}')

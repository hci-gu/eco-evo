"""SUPERSEDED by section 346 (calibrate_rule346.py: one rule, field ration per day in MJ, a = min(chain a, B1 a));
kept as the record of sections 340-345.
B1 for the mammals (user 2026-12-01: "ta fram B1 for tumlare och sal"): one factor s per group on every pair
so the potential (potential_mammals.py: T = 1, equal cells, start densities) = field ration per FORAGING time:
  porpoises: 17 MJ/d ingested per 40 kg (Rojano-Donate et al. 2024; FMR-based) = 155 125 MJ/t/yr gross, / foraging
    share 0.62 (Rojano-Donate 2024) = 250 202 MJ/t/yr, at each prey's static quality;
  seals (section 345, in MJ like the porpoises): the population requirement 0.30 MJ/kg/d ME (section 324.2,
    Daggdjurens saknade kostnader seals_at_sea.md; range 0.25-0.41) / 0.87 ME/GE (Olesiuk 1993) / 0.8 (a model tonne
    is the animals at sea and pays the time ashore, section 324) / foraging share 0.59 of at-sea time (Russell et al.
    2015) = 266 700 MJ GE/t/yr at each prey's static quality. 341 used 5.1 % BM/d = 4.1 kg/d over an 80 kg adult,
    but the 4.1 kg (Harkonen & Heide-Jorgensen 1991) is the per-capita mean of a ~55 kg population: 0.76 of the
    field ration (seal_ration.md). Above the potential at the pre-341 a (235 300): factor 1, no a is raised (340).
No class split (no measured one) [J]. Usage: python3 calibrate_b1_mammals.py OUT_DIR [BASE_LIB]"""
import math, os, re, subprocess, sys, yaml
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LIB = sys.argv[2] if len(sys.argv) > 2 else '/home/simon/eco-evo/fgconfig/fg_library.yaml'
HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = {'porpoises': ('MJ', 17 / 0.040 * 365 / 0.62), 'seals': ('MJ', 0.30 / 0.87 / 0.8 * 365e3 / 0.59)}
s = {'porpoises': 0.2, 'seals': 0.5}


def write(scale):
    L = yaml.safe_load(open(LIB)); fac = {}
    for k, d in L['interaction_definitions'].items():
        g = k.partition('_preys_on_')[0]
        if g in scale and d.get('preys_on'):
            fac[k] = (float(d['max_intake_rate']), scale[g]); d['max_intake_rate'] = float(d['max_intake_rate']) * scale[g]
    path = os.path.join(OUT, 'lib_b1_mammals.yaml'); yaml.safe_dump(L, open(path, 'w'), sort_keys=False, allow_unicode=True)
    return path, fac


def potential(path):
    r = subprocess.run([sys.executable, os.path.join(HERE, 'potential_mammals.py'), path], capture_output=True, text=True)
    pot = {}
    for line in r.stdout.splitlines():
        m = re.match(r'(\w+)\s+potential annual ([0-9.]+) t/t/yr, ([0-9.]+) MJ/t/yr', line)
        if m: pot[m.group(1)] = {'t': float(m.group(2)), 'MJ': float(m.group(3))}
    return pot


hist = {g: [] for g in s}
for it in range(10):
    path, fac = write(s); pot = potential(path)
    val = {g: pot[g][TARGET[g][0]] for g in s}
    print(f'iter {it}: ' + ', '.join(f'{g} s {s[g]:.4g} pot {val[g]:.4g} / {TARGET[g][1]:.4g} {TARGET[g][0]}' for g in s), flush=True)
    if all(abs(val[g] / TARGET[g][1] - 1) < 0.005 for g in s):
        break
    for g in s:
        hist[g].append((math.log(s[g]), math.log(val[g])))
        slope = 0.5
        if len(hist[g]) >= 2:
            (x0, y0), (x1, y1) = hist[g][-2:]
            slope = min(max((y1 - y0) / (x1 - x0) if x1 != x0 else 0.5, 0.02), 1.0)
        s[g] = math.exp(math.log(s[g]) + (math.log(TARGET[g][1]) - math.log(val[g])) / slope)
print('final scales', s)
for k, (a0, f) in sorted(fac.items()):
    print(f'  {k}: a {a0:.6g} x {f:.5g} = {a0 * f:.6g}')

"""All-groups B1 without the active-share / foraging-share divisor (resume 344.12), from today's library:
one extra multiplier per predator on every pair it eats (class split kept) so the budget_gate 298 potential
equals field ration per fish-day. Usage: python3 calib_nodiv.py OUT_DIR"""
import math, os, re, subprocess, sys, yaml
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
LIB = '/home/simon/eco-evo/fgconfig/fg_library.yaml'
SCR = '/home/simon/eco-evo/research_notes/Mötestakt ur magar/scripts'
TARGET = {'benthivorous_fish': ('t', 4.46), 'whiting': ('t', 4.2), 'planktivorous_fish': ('t', 6.2),
          'predatory_fish': ('t', 2.83), 'seals': ('t', 0.051 * 365 / 0.8), 'porpoises': ('MJ', 17 / 0.040 * 365)}
s = {'benthivorous_fish': 0.26, 'whiting': 0.4, 'planktivorous_fish': 0.8, 'predatory_fish': 0.5,
     'seals': 0.45, 'porpoises': 0.55}
def write(scale):
    L = yaml.safe_load(open(LIB)); out = {}
    for k, d in L['interaction_definitions'].items():
        g, _, prey = k.partition('_preys_on_')
        if g in scale and d.get('preys_on') and d.get('max_intake_rate') is not None:
            out[k] = float(d['max_intake_rate']); d['max_intake_rate'] = out[k] * scale[g]
    p = os.path.join(OUT, 'lib_nodiv.yaml'); yaml.safe_dump(L, open(p, 'w'), sort_keys=False, allow_unicode=True)
    return p, out
def pot(path):
    res = {}
    r = subprocess.run([sys.executable, os.path.join(SCR, 'potential_lib.py'), path], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        m = re.match(r'(\w+)\s+potential t/t/yr annual ([0-9.]+);', line)
        if m: res[m.group(1)] = {'t': float(m.group(2))}
    r = subprocess.run([sys.executable, os.path.join(SCR, 'potential_mammals.py'), path], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        m = re.match(r'(\w+)\s+potential annual ([0-9.]+) t/t/yr, ([0-9.]+) MJ/t/yr', line)
        if m: res[m.group(1)] = {'t': float(m.group(2)), 'MJ': float(m.group(3))}
    return res
base = pot(LIB); print('base', {g: base[g][TARGET[g][0]] for g in TARGET}, flush=True)
hist = {g: [(0.0, math.log(base[g][TARGET[g][0]]))] for g in s}
for it in range(8):
    path, a0 = write(s); P = pot(path); v = {g: P[g][TARGET[g][0]] for g in s}
    print(f'iter {it}: ' + ', '.join(f'{g} x{s[g]:.4g} {v[g]:.4g}/{TARGET[g][1]:.4g}' for g in s), flush=True)
    if all(abs(v[g] / TARGET[g][1] - 1) < 0.01 for g in s): break
    for g in s:
        hist[g].append((math.log(s[g]), math.log(v[g])))
        (x0, y0), (x1, y1) = hist[g][-2:]
        slope = min(max((y1 - y0) / (x1 - x0) if x1 != x0 else 0.5, 0.05), 1.0)
        s[g] = math.exp(math.log(s[g]) + (math.log(TARGET[g][1]) - math.log(v[g])) / slope)
print('final scales', s); print('other potentials', {g: P[g] for g in P if g not in s})

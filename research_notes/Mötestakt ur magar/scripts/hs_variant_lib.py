"""A library copy with the water column's pairs re-derived at another saithe day scale height Hs (2026-12-04, user:
"Kor alternativ 1 med Hs 40 m"), for a policy-free sensitivity only. Never a library value: the in-area field
(HERAS / IESSNS, "Sejens hojd over botten") supports Hs 15 m (9-31 m); 40 m is the bracket's upper end.

Inputs: the section 280 / 299 chain (Mork. i synparen run_chain_ke.sh at Ke 0.002, K_deep 0.09) run twice in mirrored
roots, once with krill_pairs_wc.py's central Hs_saithe 15 (must reproduce lib_349P's WC tables) and once with 40.
For each WC pair with a band derivation: depth_access_table, dark_ratio and stage_access are taken from the Hs run;
the chain a moves by a40 / a15; then the copy-P level is restored per pair: each pair's a is scaled until its
potential (budget_gate section 298 block, the convention calibrate_perpair.py calibrated in) equals the copy-P
target of rule348/perpair/calibrate.log; a = min(chain a at Hs, factor x chain a) as there (a capped pair is
reported, not compensated). Only predatory_fish_preys_on_* change.

Usage: python3 hs_variant_lib.py FINAL15.json FINALHS.json BASE_LIB OUT_LIB"""
import json, os, re, subprocess, sys
import yaml

ROOT = '/home/simon/eco-evo'
HERE = os.path.dirname(os.path.abspath(__file__))
F15, FHS, BASE, OUT = sys.argv[1:5]
f15 = json.load(open(F15))['final']; fhs = json.load(open(FHS))['final']
L = yaml.safe_load(open(BASE, encoding='utf-8-sig'))
IT = L['interaction_definitions']
CALLOG = os.path.join(HERE, '..', 'rule348', 'perpair', 'calibrate.log')
CHAIN = yaml.safe_load(open(os.path.join(HERE, '..', 'rule348', 'chain_lib.yaml'), encoding='utf-8-sig'))['interaction_definitions']
target, chain348 = {}, {}
for line in open(CALLOG):
    m = re.match(r'\s+(predatory_fish_preys_on_\w+)\s+a348 (\S+) -> (\S+) .*potential (\S+) / target (\S+) t', line)
    if m:
        target[m.group(1)] = float(m.group(5))

# 1. reproduction: lib_349P's WC tables must be the Hs 15 run's
for k, v in f15.items():
    if not k.startswith('predatory_fish_preys_on_'):
        continue
    lib = IT[k]
    for key in ('depth_access_table', 'dark_ratio', 'stage_access'):
        if key in v and v[key] is not None:
            assert lib.get(key) == v[key], (k, key, lib.get(key), v[key])
print('reproduction: lib_349P WC tables, dark_ratio and stage_access = the Hs 15 chain run (exact)')

# 2. shapes and chain a from the Hs run
cap = {}
for k, v in fhs.items():
    if not k.startswith('predatory_fish_preys_on_'):
        continue
    lib = IT[k]
    old = {kk: lib.get(kk) for kk in ('depth_access_table', 'dark_ratio', 'stage_access', 'max_intake_rate')}
    r = float(v['max_intake_rate']) / float(f15[k]['max_intake_rate'])
    for key in ('depth_access_table', 'dark_ratio', 'stage_access'):
        if key in v and v[key] is not None:
            lib[key] = v[key]
    lib['max_intake_rate'] = float(lib['max_intake_rate']) * r
    cap[k] = float(CHAIN[k]['max_intake_rate']) * r   # copy P's cap (rule348/chain_lib.yaml, the pre-340 a) at Hs
    print(f'{k}: chain a x{r:.3f}; dark_ratio {old["dark_ratio"]} -> {lib.get("dark_ratio")}; stage_access '
          f'{old["stage_access"]} -> {lib.get("stage_access")}')
    if old['depth_access_table']:
        print('   depth table ' + ' / '.join(f'{d["factor"]:.4g}' for d in old['depth_access_table'][::2])
              + '  ->  ' + ' / '.join(f'{d["factor"]:.4g}' for d in lib['depth_access_table'][::2]))


def potentials(path):
    out = subprocess.run([sys.executable, os.path.join(HERE, 'calibrate_perpair.py'), '--potential', path],
                         capture_output=True, text=True, cwd=ROOT)
    line = [l for l in out.stdout.splitlines() if l.startswith('JSON ')]
    if not line:
        raise RuntimeError(out.stderr[-3000:])
    rec = json.loads(line[0][5:])['predatory_fish']
    import numpy as np
    return {p: float(np.mean([m[p] for m in rec])) for p in rec[0]}


# 3. restore each pair's copy-P potential (shared handling couples the pairs: iterate)
for it in range(8):
    yaml.safe_dump(L, open(OUT, 'w'), sort_keys=False, allow_unicode=True)
    pot = potentials(OUT)
    worst = 0.0
    for k, t in target.items():
        prey = k.replace('predatory_fish_preys_on_', '')
        if prey not in pot or pot[prey] <= 0 or t <= 0:
            continue
        f = t / pot[prey]
        worst = max(worst, abs(f - 1))
        a_new = float(IT[k]['max_intake_rate']) * f
        if k in cap and a_new > cap[k]:
            a_new = cap[k]
        IT[k]['max_intake_rate'] = float(f'{a_new:.6g}')
    print(f'iter {it}: worst |potential/target - 1| {worst:.4f}; ' + ', '.join(f'{p} {v:.3f}' for p, v in pot.items()))
    if worst < 0.002:
        break
yaml.safe_dump(L, open(OUT, 'w'), sort_keys=False, allow_unicode=True)
pot = potentials(OUT)
for k, t in target.items():
    prey = k.replace('predatory_fish_preys_on_', '')
    a = float(IT[k]['max_intake_rate'])
    print(f'  {k:45s} a {a:.4g} (chain {cap.get(k, float("nan")):.4g}{" CAPPED" if k in cap and a >= cap[k] * 0.9999 else ""})'
          f' potential {pot.get(prey, 0):.3f} / target {t:.3f}')
print('wrote', OUT)

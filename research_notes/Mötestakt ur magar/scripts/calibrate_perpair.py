"""Acceptance-test copy P (2026-12-03, user: "ta fram båda kopiorna"): section 348's rule with B1 PER PAIR.

Every pair of every reserve-room DM (five fish groups, seals, porpoises) gets its own factor so that its potential
(budget_gate 298 machinery: T = 1, design densities, fish at the field spread, mammals at equal cells; annual mean,
mackerel presence-weighted as in 348) equals the group's field ration in tonnes x the pair's BOOKED share of the
diet (M2_j x B_j at the start densities, the same booked diet the 348 targets use). The group's ration in tonnes is
the 348 energy target / the booked diet's energy, so the energy total stays the 348 target by construction.
a = min(chain a, factor x chain a) as in 346 / 348; a pair at the chain cap is reported, never compensated on other
pairs. Pairs with no booked M2 keep their 348 a. predation_mortality is untouched.
Usage: python3 calibrate_perpair.py OUT_DIR CHAIN_LIB [BASE_LIB]  (BASE = the 348 library)."""
import contextlib, inspect, io, json, math, os, runpy, subprocess, sys
import numpy as np, yaml

ROOT = '/home/simon/eco-evo'

if len(sys.argv) > 1 and sys.argv[1] == '--potential':
    lib = sys.argv[2]
    sys.path.insert(0, ROOT); os.chdir(ROOT)
    import train as train_mod
    _orig = train_mod._ProbeEnvBuilder.__init__
    def _init(self, *a, **kw):
        kw['library_path'] = lib
        _orig(self, *a, **kw)
    train_mod._ProbeEnvBuilder.__init__ = _init
    import lib.diagnostics.field_diet as fd
    fd.USE_DESIGN_DENSITY = True
    fd.POTENTIAL_PER_TICK = os.environ.get('PER_TICK', '1') != '0'   # section 350; PER_TICK=0: the 298-349 reading
    fd.FIELD_QB.setdefault('porpoises', (1.0, 'placeholder')); fd.FIELD_QB.setdefault('seals', (1.0, 'placeholder'))
    orig = fd.potential_ration; REC = {}
    def wrapped(*a, **kw):
        loc = inspect.currentframe().f_back.f_locals
        out = orig(*a, **kw)
        REC.setdefault(loc.get('pid'), []).append({r[0]: float(t) for t, r in zip(out[1], loc.get('rows'))})
        return out
    fd.potential_ration = wrapped
    sys.argv = ['budget_gate.py']
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
    print('JSON ' + json.dumps(REC))
    sys.exit(0)

OUT, CHAIN = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
BASE = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.join(ROOT, 'fgconfig/fg_library.yaml')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
from lib.diagnostics.field_diet import FIELD_QB, design_density

GROUPS = ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish', 'mackerel', 'seals', 'porpoises']
L0 = yaml.safe_load(open(BASE)); SP = L0['species_definitions']; IT = L0['interaction_definitions']
CH = yaml.safe_load(open(CHAIN))['interaction_definitions']
PRESENCE = np.array(SP['mackerel']['outside_season'], dtype=float)


def quality(pid):
    s = SP[pid]; e = float(s.get('energy_content', 0) or 0)
    if s.get('prey_includes_reserve'):
        e += float(s.get('max_energy_reserve', 0) or 0) * float(s.get('reserve_reference_fill', 0.5) or 0.5)
    return e


def densities():
    man = yaml.safe_load(open(os.path.join(ROOT, 'mareld2.yaml'), encoding='utf-8-sig'))
    meta = man['project_metadata']; area = float(meta['reference_grid_width']) * float(meta['reference_grid_height'])
    out = {}
    for v in man.values():
        if isinstance(v, list):
            for e in v:
                if isinstance(e, dict) and 'group_id' in e and e.get('inference_initial_biomass') is not None:
                    out[e['group_id']] = float(e['inference_initial_biomass']) / area
    return out


DENS = densities()


def booked(g):
    rows = {}
    for k, d in IT.items():
        p, _, prey = k.partition('_preys_on_')
        if p != g or not d.get('preys_on'):
            continue
        m2 = float(d.get('predation_mortality', 0) or 0)
        if m2 > 0 and prey in DENS:
            rows[prey] = (m2, m2 * DENS[prey])
    flow = sum(f for _, f in rows.values())
    e = sum(f * quality(p) for p, (_, f) in rows.items()) / flow
    return e, {p: f / flow for p, (_, f) in rows.items()}, {p: m2 for p, (m2, _) in rows.items()}, flow


TARGET_MJ = {}
for g in ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish']:
    TARGET_MJ[g] = FIELD_QB[g][0] * booked(g)[0]
TARGET_MJ['mackerel'] = 4.99 * booked('mackerel')[0]
TARGET_MJ['seals'] = 0.30 / 0.87 / 0.8 * 365e3
TARGET_MJ['porpoises'] = 17 / 0.040 * 365
PAIR_T = {}; INFO = {}
for g in GROUPS:
    e, sh, m2, flow = booked(g)
    ration_t = TARGET_MJ[g] / e
    INFO[g] = dict(target_MJ=TARGET_MJ[g], e_booked=e, ration_t=ration_t, shares=sh,
                   booked_flow_over_ration=flow / (ration_t * DENS[g]))
    for p, s in sh.items():
        PAIR_T[f'{g}_preys_on_{p}'] = ration_t * s
    print(f"{g:20s} target {TARGET_MJ[g]:8.0f} MJ = {ration_t:6.2f} t/t/yr at booked {e:5.0f} MJ/t; "
          f"booked flow / (ration x B) {INFO[g]['booked_flow_over_ration']:.3f}; shares "
          + ' '.join(f'{p[:6]} {s:.3f}' for p, s in sh.items()), flush=True)


def potential(path):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--potential', path], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith('JSON ')]
    if not line:
        raise RuntimeError(r.stderr[-3000:])
    rec = json.loads(line[0][5:]); out = {}
    for g in GROUPS:
        months = rec[g][-12:]
        w = PRESENCE if g == 'mackerel' else np.ones(12)
        for p in months[0]:
            v = np.array([m[p] for m in months])
            out[f'{g}_preys_on_{p}'] = float((v * w).sum() / w.sum())
    return out


A0 = {k: float(IT[k]['max_intake_rate']) for k in PAIR_T}
F = {k: A0[k] / float(CH[k]['max_intake_rate']) for k in PAIR_T}     # factor on the chain a, from 348


def write(F):
    L = yaml.safe_load(open(BASE))
    for k, f in F.items():
        L['interaction_definitions'][k]['max_intake_rate'] = float(f'{float(CH[k]["max_intake_rate"]) * f:.6g}')
    path = os.path.join(OUT, 'lib_P.yaml')
    yaml.safe_dump(L, open(path, 'w'), sort_keys=False, allow_unicode=True)
    return path


# Damped fixed-point update on log a (take_j ~ a_j at a fixed denominator; shared handling couples the pairs):
# per-pair secant slopes oscillated (first run), so one constant exponent and a step limit of x/: 3.
for it in range(30):
    path = write(F); P = potential(path)
    ratio = {k: P[k] / PAIR_T[k] for k in PAIR_T}
    worst = max(abs(math.log(r)) for k, r in ratio.items() if F[k] < 1.0 or r > 1.0)
    print(f'iter {it}: worst |log ratio| {worst:.4f}; capped {sum(1 for f in F.values() if f >= 1.0)}', flush=True)
    if worst < 0.005:
        break
    for k in PAIR_T:
        step = max(-math.log(3.0), min(math.log(3.0), -0.7 * math.log(ratio[k])))
        F[k] = min(1.0, F[k] * math.exp(step))
path = write(F); P = potential(path)
res = dict(info=INFO, pairs={k: dict(chain=float(CH[k]['max_intake_rate']), a348=A0[k], factor=F[k],
                                     a=float(CH[k]['max_intake_rate']) * F[k], target_t=PAIR_T[k], potential_t=P[k],
                                     capped=F[k] >= 1.0) for k in sorted(PAIR_T)})
json.dump(res, open(os.path.join(OUT, 'factors.json'), 'w'), indent=1)
for k in sorted(PAIR_T):
    r = res['pairs'][k]
    print(f"  {k:45s} a348 {r['a348']:.4g} -> {r['a']:.4g} (x{r['a'] / r['a348']:.3f}) potential {r['potential_t']:.3f}"
          f" / target {r['target_t']:.3f} t{'  CAPPED at chain a' if r['capped'] else ''}")
unbooked = sorted(k for k, d in IT.items() if d.get('preys_on') and k.partition('_preys_on_')[0] in GROUPS
                  and k not in PAIR_T)
print('pairs without a booked M2 (348 a kept):', unbooked)

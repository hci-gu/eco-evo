"""Acceptance-test copy H (2026-12-03): the 348 rule with every target x MARGIN (env, default 1/0.75 = the
baseline run's realised / field ration; a DIAGNOSTIC of cause read off model output, never a library value).
Writes OUT_DIR/lib_H.yaml. Was section 348: section 346's rule with the prey (and own) density at its DESIGNED month value in the box
(field_diet.design_density; env DESIGN=0 restores 346's start densities, the reproduction check).
Copy of calibrate_rule346.py:

Section 346, the consistent rule (user: "Implementera din konsekventa regel"). B1 for every decision maker on the
reserve room, one convention:
  a = min(chain a, B1 a), the B1 a setting the engine potential (budget_gate 298: T = 1, annual mean, start
  densities; the fish at their field bed-depth spread, the mammals at equal cells as in 341-343) equal to the field
  ration PER DAY (no activity / foraging-share divisor), in gross MJ per tonne per year at each prey's static
  quality (lean + reserve at its reference fill).
Chain a = the library before section 340 (git 81cb675^): the encounter chain with the 296 / 299 measured-a factors,
before any B1; seals and porpoises before 341 / 343.
Targets:
  fish: field Q/B (lib/diagnostics/field_diet.FIELD_QB; mackerel the need 4.99 per tonne present, 340) x the gross
  energy per tonne of the BOOKED diet (shares M2_j x B_j at the start densities, budget_gate's booked diet): the
  field ration in energy, so a potential diet richer than the booked one is not handed extra energy;
  seals: 0.30 MJ/kg/d ME (324.2) / 0.87 ME/GE (Olesiuk 1993) / 0.8 at sea (324) = 157 330 MJ GE/t/yr (344.14);
  porpoises: 17 MJ/d ingested per 40 kg (Rojano-Donate 2024) = 155 125 MJ GE/t/yr.
Class split kept for the benthivores (337 Q1: bed 1/679, fish 1/74, rest 1/235 x s); one factor elsewhere.
Usage: python3 calibrate_rule346.py OUT_DIR CHAIN_LIB [BASE_LIB]   (writes OUT_DIR/lib_346.yaml, factors.json)."""
import contextlib, inspect, io, json, math, os, runpy, subprocess, sys
import numpy as np, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = '/home/simon/eco-evo'

if len(sys.argv) > 1 and sys.argv[1] == '--potential':
    # Child mode: print per-group monthly potential (t, gross MJ at static quality) for one library copy.
    lib = sys.argv[2]
    sys.path.insert(0, ROOT); os.chdir(ROOT)
    import train as train_mod
    _orig = train_mod._ProbeEnvBuilder.__init__
    def _init(self, *a, **kw):
        kw['library_path'] = lib
        _orig(self, *a, **kw)
    train_mod._ProbeEnvBuilder.__init__ = _init
    import lib.diagnostics.field_diet as fd
    fd.USE_DESIGN_DENSITY = os.environ.get('DESIGN', '1') != '0'
    fd.FIELD_QB.setdefault('porpoises', (1.0, 'placeholder (346 mammals)'))
    fd.FIELD_QB.setdefault('seals', (1.0, 'placeholder (346 mammals)'))
    S = yaml.safe_load(open(lib))['species_definitions']
    def quality(pid):
        s = S[pid]; e = float(s.get('energy_content', 0) or 0)
        if s.get('prey_includes_reserve'):
            e += float(s.get('max_energy_reserve', 0) or 0) * float(s.get('reserve_reference_fill', 0.5) or 0.5)
        return e
    orig = fd.potential_ration; REC = {}
    def wrapped(*a, **kw):
        loc = inspect.currentframe().f_back.f_locals
        out = orig(*a, **kw)
        pid, rows = loc.get('pid'), loc.get('rows')
        REC.setdefault(pid, []).append((float(out[0]), float(sum(t * quality(r[0]) for t, r in zip(out[1], rows)))))
        return out
    fd.potential_ration = wrapped
    sys.argv = ['budget_gate.py']
    with contextlib.redirect_stdout(io.StringIO()):
        runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
    print('JSON ' + json.dumps(REC))
    sys.exit(0)

OUT, CHAIN = sys.argv[1], sys.argv[2]
BASE = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, 'fgconfig/fg_library.yaml')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT)
from lib.diagnostics.field_diet import FIELD_QB

GROUPS = ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish', 'mackerel', 'seals', 'porpoises']
BED = ('benthic_infauna', 'mobile_epifauna', 'norway_lobster')
FISH = ('planktivorous_fish', 'whiting', 'benthivorous_fish', 'mackerel')
REL_BENTH = {'bed': 1 / 679, 'fish': 1 / 74, 'pel': 1 / 235}
L0 = yaml.safe_load(open(BASE)); SP = L0['species_definitions']; IT = L0['interaction_definitions']
CH = yaml.safe_load(open(CHAIN))['interaction_definitions']
PRESENCE = SP['mackerel']['outside_season']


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


def booked_energy(g):
    num = den = 0.0; rows = []
    for k, d in IT.items():
        p, _, prey = k.partition('_preys_on_')
        if p != g or not d.get('preys_on'):
            continue
        m2 = float(d.get('predation_mortality', 0) or 0)
        if m2 <= 0 or prey not in DENS:
            continue
        f = m2 * DENS[prey]; num += f * quality(prey); den += f; rows.append((prey, f))
    return num / den, {p: f / den for p, f in rows}


TARGET = {}; INFO = {}
for g in ['benthivorous_fish', 'whiting', 'planktivorous_fish', 'predatory_fish']:
    e, sh = booked_energy(g); TARGET[g] = FIELD_QB[g][0] * e; INFO[g] = dict(qb=FIELD_QB[g][0], e_booked=e, shares=sh)
e, sh = booked_energy('mackerel'); TARGET['mackerel'] = 4.99 * e; INFO['mackerel'] = dict(qb=4.99, e_booked=e, shares=sh)
TARGET['seals'] = 0.30 / 0.87 / 0.8 * 365e3
TARGET['porpoises'] = 17 / 0.040 * 365
MARGIN = float(os.environ.get('MARGIN', 1 / 0.75))
TARGET = {g: v * MARGIN for g, v in TARGET.items()}
print(f'margin x{MARGIN:.4f} on every target', flush=True)
for g in GROUPS:
    print(f'target {g:20s} {TARGET[g]:9.0f} MJ GE/t/yr' + (f"  (Q/B {INFO[g]['qb']} x booked {INFO[g]['e_booked']:.0f} MJ/t)" if g in INFO else ''), flush=True)


def pair_factor(g, prey, s):
    if g == 'benthivorous_fish':
        cls = 'bed' if prey in BED else 'fish' if prey in FISH else 'pel'
        return REL_BENTH[cls] * s
    return s


def write(scale):
    L = yaml.safe_load(open(BASE)); fac = {}
    for k, d in L['interaction_definitions'].items():
        g, _, prey = k.partition('_preys_on_')
        if g in scale and d.get('preys_on'):
            f = min(1.0, pair_factor(g, prey, scale[g]))
            a0 = float(CH[k]['max_intake_rate']); d['max_intake_rate'] = a0 * f; fac[k] = (a0, f)
    path = os.path.join(OUT, 'lib_H.yaml'); yaml.safe_dump(L, open(path, 'w'), sort_keys=False, allow_unicode=True)
    return path, fac


def potential(path):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--potential', path], capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith('JSON ')]
    if not line:
        raise RuntimeError(r.stderr[-3000:])
    rec = json.loads(line[0][5:]); out = {}
    for g in GROUPS:
        v = np.array(rec[g]); t, mj = v[:, 0], v[:, 1]
        if g == 'mackerel':
            w = np.array(PRESENCE, dtype=float); out[g] = dict(t=float((t * w).sum() / w.sum()), MJ=float((mj * w).sum() / w.sum()))
        else:
            out[g] = dict(t=float(t.mean()), MJ=float(mj.mean()))
    return out


s = {'benthivorous_fish': 2.016107, 'whiting': 0.1257675, 'planktivorous_fish': 0.0996911, 'predatory_fish': 0.5927317,
     'mackerel': 0.1258944, 'seals': 0.3835007, 'porpoises': 0.00752296}   # the 348 result
hist = {g: [] for g in GROUPS}
for it in range(12):
    path, fac = write(s); P = potential(path)
    print(f'iter {it}: ' + ', '.join(f"{g[:6]} s {s[g]:.4g} {P[g]['MJ'] / TARGET[g]:.3f}" for g in GROUPS), flush=True)
    if all(abs(P[g]['MJ'] / TARGET[g] - 1) < 0.005 for g in GROUPS):
        break
    for g in GROUPS:
        hist[g].append((math.log(s[g]), math.log(P[g]['MJ'])))
        slope = 0.6
        if len(hist[g]) >= 2:
            (x0, y0), (x1, y1) = hist[g][-2:]
            slope = min(max((y1 - y0) / (x1 - x0) if x1 != x0 else 0.6, 0.02), 1.0)
        s[g] = math.exp(math.log(s[g]) + (math.log(TARGET[g]) - math.log(P[g]['MJ'])) / slope)
capped = {k: v for k, v in fac.items() if v[1] >= 1.0}
res = dict(scales=s, targets=TARGET, info=INFO, potential=P, capped=sorted(capped),
           pairs={k: dict(chain=a0, factor=f, a=a0 * f) for k, (a0, f) in sorted(fac.items())})
json.dump(res, open(os.path.join(OUT, 'factors.json'), 'w'), indent=1)
print('final scales', s)
for g in GROUPS:
    print(f"  {g:20s} potential {P[g]['t']:.3f} t/t/yr, {P[g]['MJ']:.0f} MJ (target {TARGET[g]:.0f}); MJ per t {P[g]['MJ'] / P[g]['t']:.0f}")
for k, (a0, f) in sorted(fac.items()):
    print(f'  {k}: chain {a0:.6g} x {f:.5g} = {a0 * f:.6g}')
print('capped at chain a:', sorted(capped) or 'none')

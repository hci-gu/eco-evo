"""Section 348 check. Mammal potential (budget_gate 298 machinery, T=1, equal cells, annual mean) with each prey's
density scaled by a factor. Usage: pot_realised.py LIB.yaml '{"planktivorous_fish":0.63,...}'"""
import inspect, os, runpy, sys, contextlib, io, json
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
lib = sys.argv[1]; F = json.loads(sys.argv[2])
import train as train_mod
_orig_init = train_mod._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = lib; _orig_init(self, *a, **kw)
train_mod._ProbeEnvBuilder.__init__ = _init
import lib.diagnostics.field_diet as fd
fd.USE_DESIGN_DENSITY = False   # factors are realised / START density (section 348)
fd.FIELD_QB.setdefault('porpoises', (1.0, 'placeholder')); fd.FIELD_QB.setdefault('seals', (1.0, 'placeholder'))
S = yaml.safe_load(open(lib))['species_definitions']
def quality(pid):
    s = S[pid]; e = float(s.get('energy_content', 0) or 0)
    if s.get('prey_includes_reserve'):
        e += float(s.get('max_energy_reserve', 0) or 0) * float(s.get('reserve_reference_fill', 0.5) or 0.5)
    return e
orig = fd.potential_ration; REC = {}
def wrapped(attack, handling, prey, *a, **kw):
    loc = inspect.currentframe().f_back.f_locals
    pid, rows = loc.get('pid'), loc.get('rows')
    prey = np.asarray(prey, dtype=np.float64).copy()
    if pid in ('porpoises', 'seals'):
        for k, r in enumerate(rows):
            prey[k] *= F.get(r[0], 1.0)
    out = orig(attack, handling, prey, *a, **kw)
    if pid in ('porpoises', 'seals'):
        REC.setdefault(pid, []).append((out[0], float(sum(t * quality(r[0]) for t, r in zip(out[1], rows))),
                                        {r[0]: float(t) for t, r in zip(out[1], rows)}))
    return out
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
TARGET = {'porpoises': 155125.0, 'seals': 157330.0}
for pid, v in REC.items():
    t = np.array([x[0] for x in v]); e = np.array([x[1] for x in v])
    share = {}
    for x in v:
        for k, val in x[2].items(): share[k] = share.get(k, 0) + val / len(v)
    print(f"{pid:10s} {t.mean():6.2f} t/t/yr {e.mean():8.0f} MJ/t/yr = {e.mean()/TARGET[pid]:.2f} x target; "
          + ' '.join(f"{k[:5]} {val:.2f}" for k, val in share.items() if val > 0.05)
          + "; months MJ/target " + ' '.join(f"{x/TARGET[pid]:.2f}" for x in e))

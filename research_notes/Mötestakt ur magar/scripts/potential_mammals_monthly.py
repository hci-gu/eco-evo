"""Mammal potential per calendar month with each prey's density = start density x a monthly factor
(realised probe series). Usage: pot_monthly.py LIB.yaml FACTORS.json  (FACTORS: {prey: [12 factors Jan..Dec]})"""
import inspect, os, runpy, sys, contextlib, io, json
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
lib = sys.argv[1]; F = json.load(open(sys.argv[2]))
import train as train_mod
_orig_init = train_mod._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = lib; _orig_init(self, *a, **kw)
train_mod._ProbeEnvBuilder.__init__ = _init
import lib.diagnostics.field_diet as fd
fd.USE_DESIGN_DENSITY = os.environ.get('DESIGN','0') == '1'
fd.FIELD_QB.setdefault('porpoises', (1.0, 'p')); fd.FIELD_QB.setdefault('seals', (1.0, 'p'))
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
        m = len(REC.get(pid, []))
        for k, r in enumerate(rows):
            f = F.get(r[0]); prey[k] *= (f[m] if f is not None else 1.0)
        kw2 = dict(kw)
        if kw2.get('predator') is not None and F.get('_own_' + pid):
            kw2['predator'] = np.asarray(kw2['predator']) * F['_own_' + pid][m]
        out = orig(attack, handling, prey, *a, **kw2)
        REC.setdefault(pid, []).append(float(sum(t * quality(r[0]) for t, r in zip(out[1], rows))))
        return out
    return orig(attack, handling, prey, *a, **kw)
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
TARGET = {'porpoises': 155125.0, 'seals': 157330.0}
for pid, e in REC.items():
    e = np.array(e) / TARGET[pid]
    print(f"{pid:10s} mean {e.mean():.2f}  Jan..Dec " + ' '.join(f"{x:.2f}" for x in e))

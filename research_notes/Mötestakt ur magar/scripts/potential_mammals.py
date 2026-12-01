"""Engine potential (budget_gate 298 machinery: T = 1, equal cells, start densities, annual mean) of the
mammals for a library copy, in t prey / t / yr and in gross MJ / t / yr at each prey's static quality
(lean + reserve at its reference fill). Usage: python3 potential_mammals.py LIB.yaml"""
import inspect, os, runpy, sys, contextlib, io
import numpy as np, yaml
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
lib = sys.argv[1]
import train as train_mod
_orig_init = train_mod._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = lib
    _orig_init(self, *a, **kw)
train_mod._ProbeEnvBuilder.__init__ = _init
import lib.diagnostics.field_diet as fd
fd.FIELD_QB.setdefault('porpoises', (1.0, 'placeholder (section 340 mammals)'))
fd.FIELD_QB.setdefault('seals', (1.0, 'placeholder (section 340 mammals)'))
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
    if pid in ('porpoises', 'seals'):
        REC.setdefault(pid, []).append((out[0], float(sum(t * quality(r[0]) for t, r in zip(out[1], rows)))))
    return out
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
with contextlib.redirect_stdout(io.StringIO()):
    runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
for pid, v in REC.items():
    t = np.array([x[0] for x in v]); e = np.array([x[1] for x in v])
    print(f"{pid:12s} potential annual {t.mean():.2f} t/t/yr, {e.mean():.0f} MJ/t/yr; months t " + ' '.join(f'{x:.1f}' for x in t))

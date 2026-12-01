"""Engine potential ration (T = 1, field spread, start densities; budget_gate 298) for a library copy, per group,
monthly and annual, t/t/yr. Usage: python3 potential_lib.py LIB.yaml"""
import inspect, os, runpy, sys, contextlib, io
import numpy as np
sys.path.insert(0, '/home/simon/eco-evo'); os.chdir('/home/simon/eco-evo')
lib = sys.argv[1]
import train as train_mod
_orig_init = train_mod._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = lib
    _orig_init(self, *a, **kw)
train_mod._ProbeEnvBuilder.__init__ = _init
import lib.diagnostics.field_diet as fd
orig = fd.potential_ration; REC = {}
def wrapped(*a, **kw):
    loc = inspect.currentframe().f_back.f_locals
    out = orig(*a, **kw)
    REC.setdefault(loc.get('pid'), []).append(out[0])
    return out
fd.potential_ration = wrapped
sys.argv = ['budget_gate.py']
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')
for pid, v in REC.items():
    print(f"{pid:20s} potential t/t/yr annual {np.mean(v):.2f}; months " + ' '.join(f'{x:.1f}' for x in v))

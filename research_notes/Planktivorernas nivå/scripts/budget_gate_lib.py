"""tools/probes/budget_gate.py on another library (the probe builder's library_path patched, as
calibrate_perpair.py --potential does). Usage: python3 budget_gate_lib.py LIBRARY"""
import os, runpy, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
lib = os.path.abspath(sys.argv[1])
import train as train_mod
_orig = train_mod._ProbeEnvBuilder.__init__
def _init(self, *a, **kw):
    kw['library_path'] = lib
    _orig(self, *a, **kw)
train_mod._ProbeEnvBuilder.__init__ = _init
sys.argv = ['budget_gate.py']
runpy.run_path('tools/probes/budget_gate.py', run_name='__main__')

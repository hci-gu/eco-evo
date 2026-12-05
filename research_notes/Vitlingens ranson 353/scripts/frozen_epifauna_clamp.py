"""Diagnostic clamp (nothing applied): whiting_ration_probe.py with mobile_epifauna reset after every tick to
its state at the first scored tick (after the warm-up), so the predators always meet the start epifauna.
Does whiting still decline? Usage: as whiting_ration_probe.py."""
import os, runpy, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from lib.environments.ecosystem_env.environment import EcosystemEnvironment
_step = EcosystemEnvironment.step
_held = {}

def step(self, *a, **k):
    fg = self.fgs['mobile_epifauna']
    if not _held:
        _held.update(B=np.array(fg.biomass, copy=True), E=np.array(fg.energy_reserve, copy=True))
    out = _step(self, *a, **k)
    np.copyto(fg.biomass, _held['B']); np.copyto(fg.energy_reserve, _held['E'])
    return out

EcosystemEnvironment.step = step
_settle_done = {}
import lib.runners.warmup as warmup
_settle = warmup.settle
def settle(env, *a, **k):
    r = _settle(env, *a, **k); _held.clear(); return r      # hold the post-warm-up state
warmup.settle = settle
sys.argv = [os.path.join(os.path.dirname(__file__), 'whiting_ration_probe.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')

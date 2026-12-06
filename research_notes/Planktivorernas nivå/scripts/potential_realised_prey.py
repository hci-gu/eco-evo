"""Planktivores' static potential ration (budget_gate's section 298 block: T = 1, every prey attacked, field
spread, per-tick responses) with the zooplankton at its REALISED month density from a frozen run, instead of
the flat manifest start density the copy P calibration (348-350) used (2026-12-05). Everything else as
budget_gate. Library-side or realisation-side: if the potential at the realised prey is near the realised
ration (5.1-5.2), the shortfall is the prey field the run makes; if it stays near the field Q/B 6.2, it is
foraging time, move time or placement.

Usage: python3 potential_realised_prey.py RUN.npz START_DOY [SKIP_YEARS [VIS_JSON]]
       python3 potential_realised_prey.py --row Z1,...,Z12 [VIS_JSON]   (a fixed monthly row, t/km2)
  RUN.npz: inference --output (per-tick totals); START_DOY: the calendar day of its tick 0 (after warm-up).
  VIS_JSON: zoo_access.py output; a third pass then multiplies the realised zooplankton by the month's share
  visible to the planktivores in the engine (the zooplankton's hide under the pair's floor 0.5).
"""
import io, os, re, runpy, sys
from contextlib import redirect_stdout
ROOT = '/home/simon/eco-evo'
sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np
from lib.diagnostics import field_diet

if sys.argv[1] == '--row':
    # A fixed monthly zooplankton row (t/km2, Jan-Dec), e.g. the A17 target of section 183.6; argv[3] a VIS_JSON.
    real = np.array([float(v) for v in sys.argv[2].split(',')])
    sys.argv = sys.argv[:1] + ['', '0', '0'] + sys.argv[3:]
else:
    npz, doy0 = sys.argv[1], float(sys.argv[2])
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    z = np.load(npz)
    zoo = z['zooplankton'].astype(float)
    tpd = 4
    day = (doy0 - 1 + np.arange(len(zoo)) / tpd) % 365
    keep = np.arange(len(zoo)) >= skip * 365 * tpd
    mon = np.minimum((day / (365 / 12)).astype(int), 11)
    real = np.array([zoo[keep & (mon == m)].mean() for m in range(12)]) / 3600.0      # t/km2
vis = np.ones(12)
if len(sys.argv) > 4:
    import json
    za = json.load(open(sys.argv[4]))
    zd = za['days']
    zdoy = (za['start_doy'] - 1 + np.arange(len(zd))) % 365
    zmon = np.minimum((zdoy / (365 / 12)).astype(int), 11)
    vis = np.array([np.mean([x['Zvis'] for x, mm in zip(zd, zmon) if mm == m])
                    / np.mean([x['Z'] for x, mm in zip(zd, zmon) if mm == m]) for m in range(12)])
    print('visible share by month:', ' '.join(f'{v:.2f}' for v in vis))
print('realised zooplankton t/km2 by month:', ' '.join(f'{v:.1f}' for v in real), f'(mean {real.mean():.2f})')

_orig = field_diet.design_density


def run(patch, scale=None):
    def dd(params, start_density, month=None):
        if patch and month is not None and params.get('_probe_tag') == 'zoo':
            m = int(month) % 12
            return float(real[m] * (1.0 if scale is None else scale[m]))
        return _orig(params, start_density, month)
    field_diet.design_density = dd
    buf = io.StringIO()
    sys.argv = ['budget_gate.py']
    with redirect_stdout(buf):
        runpy.run_path('tools/probes/budget_gate.py', init_globals={})
    return buf.getvalue()


# Tag the zooplankton's params so the patch finds them (budget_gate builds its env inside the run).
import lib.world.functional_group as fgmod
_init = fgmod.FunctionalGroup.__init__


def _tagged(self, *a, **k):
    _init(self, *a, **k)
    if self.group_id == 'zooplankton':
        self.params['_probe_tag'] = 'zoo'


fgmod.FunctionalGroup.__init__ = _tagged
passes = [('design (library calibration)', False, None), ('realised zooplankton', True, None)]
if len(sys.argv) > 4:
    passes.append(('realised zooplankton x visible share', True, vis))
for label, patch, scale in passes:
    out = run(patch, scale)
    blk = out.split('=== potential ration at the field spread')[1]
    print(f'\n[{label}]')
    pr = False
    for l in blk.splitlines():
        if 'planktivorous_fish' in l:
            print(l); pr = True
        elif pr:
            print(l); pr = False

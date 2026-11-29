"""Sandbox: stage-specific M1 and import scaling (design 'Stadieberoende tillvaxt' section 5).
Env STAGE_M1="grp:mJ:mA,..." (per-year stage M1 that REPLACES the library M1 on that group's J and A);
env IMPORT_SCALE="grp:factor,...". Extra loss (stage M1 - library M1, either sign) applied to J and A
before the population step, reserve pro rata, booked into record['natural']."""
import os, torch
from lib.gpu import ecosystem as ge
M1 = {}
for item in filter(None, os.environ.get("STAGE_M1", "").split(",")):
    g, mj, ma = item.split(":"); M1[g] = (float(mj), float(ma))
IMP = {}
for item in filter(None, os.environ.get("IMPORT_SCALE", "").split(",")):
    g, f = item.split(":"); IMP[g] = float(f)
_init = ge.TensorEcosystem.__init__
def __init__(self, env, *a, **k):
    _init(self, env, *a, **k)
    self._sm1 = []
    if getattr(self, "stages_on", False):
        for g, (mj, ma) in M1.items():
            i = self.ids.index(g)
            lib = float(env.fgs[g].natural_mortality) * 1460.0
            self._sm1.append((i, (mj - lib) / 1460.0, (ma - lib) / 1460.0))
        for g, f in IMP.items():
            i = self.ids.index(g)
            self.stage_import[:, i] = self.stage_import[:, i] * f
ge.TensorEcosystem.__init__ = __init__
_pop = ge.TensorEcosystem.population
def population(self, biomass, reserve, seed_multiplier, light_index=None, hidden=None, dm_feed=None,
               juvenile=None, record=None):
    extra = None
    if juvenile is not None and self._sm1:
        biomass, reserve, juvenile = biomass.clone(), reserve.clone(), juvenile.clone()
        extra = torch.zeros_like(biomass[:, :, 0])
        for i, dj, da in self._sm1:
            b = biomass[:, i]; j = torch.minimum(juvenile[:, i].clamp_min(0), b); a = (b - j).clamp_min(0)
            lj, la = (j * dj).clamp(max=j), (a * da).clamp(max=a)
            nb = (b - lj - la).clamp_min(0)
            ratio = torch.where(b > 0, nb / torch.where(b > 0, b, 1.0), 1.0)
            reserve[:, i] = reserve[:, i] * ratio
            biomass[:, i] = nb
            juvenile[:, i] = (j - lj).clamp_min(0)
            extra[:, i] = (lj + la).sum(-1)
    out = _pop(self, biomass, reserve, seed_multiplier, light_index, hidden, dm_feed, juvenile, record)
    if record is not None and extra is not None and "natural" in record:
        record["natural"] = record["natural"] + extra
    return out
ge.TensorEcosystem.population = population
print(f"stagem1: stage M1 {M1}, import scale {IMP}", flush=True)

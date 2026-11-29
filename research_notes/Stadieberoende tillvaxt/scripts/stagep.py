"""Sandbox: stage-dependent growth ceiling (design 'Stadieberoende tillvaxt').
Per cell the growth ceiling B g (s-u) p becomes g_A (kappa J + A)(s-u) p with
g_A = g / (1 + (kappa-1) j_ref), j_ref = annual mean of the group's start_share
(the J/B at which the library's P was read). Implemented as g -> g * phi,
phi = (1 + (kappa-1) J/B) / (1 + (kappa-1) j_ref), staged groups only."""
import torch
from lib.gpu import ecosystem as ge
_orig = ge.TensorEcosystem.movement
def movement(self, biomass, reserve, gains, actions, *a, juvenile=None, **k):
    if juvenile is None or not getattr(self, 'stages_on', False):
        return _orig(self, biomass, reserve, gains, actions, *a, juvenile=juvenile, **k)
    kap = self.stage_kappa
    jref = self.stage_start.mean(0, keepdim=True)
    jb = torch.where(biomass > 0, juvenile / torch.where(biomass > 0, biomass, 1.0), jref)
    phi = (1.0 + (kap - 1.0) * jb) / (1.0 + (kap - 1.0) * jref)
    phi = torch.where(self.stage_mask, phi, torch.ones_like(phi))
    saved = self.growth
    self.growth = saved * phi
    try:
        return _orig(self, biomass, reserve, gains, actions, *a, juvenile=juvenile, **k)
    finally:
        self.growth = saved
ge.TensorEcosystem.movement = movement
print('stagep: stage-dependent growth ceiling ON', flush=True)

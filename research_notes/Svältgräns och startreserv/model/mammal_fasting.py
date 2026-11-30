"""Section 323: field u and starve_rate for the two mammals (porpoises, harbour seals).

Run: python3 mammal_fasting.py

u (the starvation onset): the mobilisable lipid is used up and only the protein phase of ME is
left. Section 46 raised ME from the lipid / visceral reserve (porpoise 2550, seal 4675 MJ/t) to
lipid + mobilisable muscle protein (2800, 5200), so u = (ME - lipid) / ME. Check: below the
healthy seasonal lows of ../mammals_copepods.md (seals ~0.19 in September, porpoises ~0.25 in
summer; both [J]).

starve_rate (the calibrated time to death, section 46): the field time to death is Chossat's ~50 %
body-mass loss at the measured fasting loss rate, both measured at normal activity, so the model
fast runs at the ACTIVE cost (feeding_cost x RM; the trained mammals eat ~90-94 % of their ticks)
from the start fill 0.7, and starve_rate is the value whose 95 % biomass loss (T95, all animals
dead) falls on the field time. The fasting law is fasting_time.days (the engine's starvation law).
  porpoises: 24-h near-fasts lose 4.0-4.1 % of body mass, ~0.7 % of it gut contents, so 3.3 %/d
             (SEAMARCO / Kastelein et al. 2019, porpoise_winter.md of "Vintermetabolism sill och
             tumlare") -> 50 % / 3.3 %/d ~ 15 d (secondary, unverified: the mobilisable blubber lasts
             ~10-20 d at ~20 MJ/d).
  seals:     no harbour seal fasting rate (Markussen 1992 full text not obtained); Steller sea lions
             1.5 %/d in 9-14 d fasts, grey seal mothers ~2 %/d, ~0.8 %/d at the model's rest cost
             ("Parametervarden for salar i Skagerrak" energetics.md, a-umlaut); 50 % / 1.5 %/d ~ 33 d
             (25-50 d over 1-2 %/d). Harbour seal pups and grey seal mothers survive 15-21 d fasts.
"""
import importlib.util
import io
import contextlib
import math
import os

_spec = importlib.util.spec_from_file_location(
    'fasting_time', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fasting_time.py'))
ft = importlib.util.module_from_spec(_spec)
with contextlib.redirect_stdout(io.StringIO()):
    _spec.loader.exec_module(ft)

G = {  # ME (s. 46), lipid part (pre-46 ME), RM, feeding_cost (+ the section 324 time-ashore
       # multiplier, seals 0.2 / 0.8 = 0.25), starve_rate before 323, field T95 (d), bracket
    'porpoises': (2800.0, 2550.0, 60.0, 1.5, 0.5, 15.0, (10.0, 20.0)),
    'seals': (5200.0, 4675.0, 50.0, 1.5 + 0.25, 0.03, 33.0, (25.0, 50.0)),
}


def solve(me, rm, u, target):
    lo, hi = 1e-5, 50.0
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if ft.days(me, rm, u, mid)[1] > target:
            lo = mid
        else:
            hi = mid
    return hi


for g, (me, lip, rm, fc, sr0, t95, (lo, hi)) in G.items():
    u = (me - lip) / me
    cost = rm * fc
    sr = solve(me, cost, u, t95)
    print(f"{g}: u = ({me:.0f} - {lip:.0f}) / {me:.0f} = {u:.3f}; active cost {cost:.0f} MJ/t/tick")
    print(f"  starve_rate for T95 {t95:.0f} d: {sr:.3f} -> T50/T95 {ft.days(me, cost, u, sr)} d "
          f"(bracket {lo:.0f}-{hi:.0f} d: {solve(me, cost, u, hi):.3f}-{solve(me, cost, u, lo):.3f})")
    print(f"  before 323 (u 0.5, sr {sr0}): active {ft.days(me, cost, 0.5, sr0)} d, "
          f"rest {ft.days(me, rm, 0.5, sr0)} d")

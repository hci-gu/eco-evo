"""Observed long-term share of aerobic scope used by wild fish, q_obs = (FMR - SMR)/(MMR - SMR),
from otolith-carbon field metabolic rates already compiled in earlier project notes, and
the intake ceiling that a scope cap at q_obs would imply.

No inputs read; every number is quoted from the notes named below (ratios to SMR).
Run: python3 -I scripts/D_q_from_fmr.py > tables/D_q_from_fmr_stdout.txt

Sources (all via research_notes):
- "Fältmetabolism kolja och plattfisk" summary.md 1 / evidence.md E1-E4, E6-E7:
  Barents cod at 7.5 C: FMR 2.5-3.2 x SMR; haddock 275 g: FMR 79-91 mg O2/kg/h vs Tytler
  SMR 44 at 8 C; North Sea plaice 54 mg O2/kg/h at 8 C vs Fonds SMR 38.7 (150 g) / 31.2
  (400 g); benthivore group FMR 2.27 (2.02-2.54) x SMR; flatfish MMR ~3 x SMR (Fonds).
- Chung et al. 2019 [F]: wild juvenile cod FMR/SMR 1.9-3.5, literature MMR/SMR 2.3-3.5.
- "Vila och återhämtning" digestion_recovery.md point 3: MMR/SMR 3.8 (cod, Tirsgaard 2015,
  7.4 C) or 3.4 (haddock, Norin 2019); time-averaged SDA at Cmax S_C 0.6-1.0 SMR; field
  activity A 0.77-0.92 SMR (benthivore group).
q_obs is a FLOOR on the share of scope these fish tolerate over the otolith's integration
period (weeks to months), measured at their field ration, not a ceiling.
"""


def q(fmr, mmr):
    return (fmr - 1.0) / (mmr - 1.0)


rows = [
    ("Barents cod 7.5 C", (2.5, 3.2), (3.4, 3.8)),
    ("wild juvenile cod (Chung)", (1.9, 3.5), (2.3, 3.5)),
    ("haddock 275 g", (79 / 44, 91 / 44), (3.4, 3.4)),
    ("plaice 150-400 g", (54 / 38.7, 54 / 31.2), (3.0, 3.0)),
    ("benthivore group", (2.02, 2.54), (3.4, 3.8)),
]
print("population                    FMR/SMR       MMR/SMR      q_obs (low-high)")
for name, f, m in rows:
    lo = q(f[0], m[1])
    hi = min(q(f[1], m[0]), 1.0)
    print(f"{name:28s} {f[0]:4.2f}-{f[1]:4.2f}   {m[0]:3.1f}-{m[1]:3.1f}     {lo:4.2f}-{hi:4.2f}")

print("\nIntake ceiling x_max (share of the library ceiling) if the long-term mean were capped at q:")
print("x_max = (q (F - 1) - A) / S_C, A 0.77-0.92, S_C 0.6-1.0 (benthivore group numbers)")
for qq in (0.5, 0.6, 0.7, 0.8, 0.9):
    vals = []
    for F in (3.4, 3.8):
        for A in (0.92, 0.77):
            for S in (1.0, 0.6):
                vals.append((qq * (F - 1) - A) / S)
    print(f"  q {qq:3.1f}: x_max {min(vals):5.2f} - {max(vals):5.2f}")

print("\nHeadroom check for wild cod with their OWN activity (advisor review): the Barents cod")
print("FMR already contains their activity and field SDA. Going from the field ration x_f to")
print("the ceiling adds SDA (1 - x_f) S_C. q at Cmax = (FMR + (1 - x_f) S_C - 1) / (MMR - 1).")
print("cod MMR/SMR 3.8 (Tirsgaard 2015, cod) and 3.4 (haddock value, low bracket); x_f 0.36-0.52;")
print("S_C 0.6-1.0 SMR (time-averaged SDA at the ceiling).")
for mmr in (3.8, 3.4):
    for fmr in (2.5, 2.85, 3.2):
        vals = [(fmr + (1 - xf) * sc - 1) / (mmr - 1) for xf in (0.36, 0.52) for sc in (0.6, 1.0)]
        print(f"  MMR {mmr} FMR {fmr:4.2f}: q at field {(fmr - 1) / (mmr - 1):4.2f}; "
              f"headroom {mmr - fmr:4.2f} SMR; extra SDA 0.29-0.64; q at Cmax {min(vals):4.2f}-{max(vals):4.2f}")

"""Unit conversions for evidence_smr.md (saithe / water-column metabolic rates).

Pure arithmetic on the numbers quoted in evidence_smr.md; reads no file, runs no model,
fits nothing. Run: python3 -I smr_convert.py

Conventions
- oxycalorific factor 13.6 J per mg O2 (13.6 kJ/g O2)
- 1 ml O2 = 1.429 mg O2 (STPD; Sundnes 1957 reports ml)
- 1 mg O2/kg/h = 6 h x 13.6 J/mg = 81.6 J/kg/tick = 0.0816 MJ/t/tick
- temperature: Q10 2.3 (library metabolism_q10 of predatory_fish; cod SMR 2.2-2.6,
  Schurmann & Steffensen 1997 via ../../Fiskgrupper i rutan/predators/evidence_A_physiology.md Q2)
- mass: mass-specific exponent -0.27 (Sundnes 1957 pooled cod + coalfish, total b 0.73)
"""
import math

J_PER_MG = 13.6
ML_TO_MG = 1.429
TICK_H = 6.0
Q10 = 2.3
T_MODEL = 8.37          # at_50m annual mean
M_BOX = 1.2             # kg, box saithe biomass median ~50 cm
B_SPEC = 0.73 - 1.0     # Sundnes 1957 pooled exponent, mass-specific

RM = 3.29               # library resting_metabolism, MJ/t/tick
FC = 2.14               # library feeding_cost


def mj_per_tick(mg_kg_h):
    return mg_kg_h * TICK_H * J_PER_MG / 1000.0


def to_T(rate, t_from, t_to=T_MODEL, q10=Q10):
    return rate * q10 ** ((t_to - t_from) / 10.0)


def to_mass(rate, m_from, m_to=M_BOX, b=B_SPEC):
    return rate * (m_to / m_from) ** b


print(f"1 mg O2/kg/h = {mj_per_tick(1):.4f} MJ/t/tick; 1 MJ/t/tick = {1/mj_per_tick(1):.2f} mg O2/kg/h")
print(f"library RM {RM} = {RM/mj_per_tick(1):.1f} mg O2/kg/h; RM x feeding_cost = {RM*FC:.2f} MJ/t/tick "
      f"= {RM*FC/mj_per_tick(1):.1f} mg O2/kg/h")
print()

# 1. Sundnes 1957: steady (post-acclimation) closed-aquarium rates read from Figs 1-4 (ml O2/kg/h)
print("1. Sundnes 1957 (fasted 3-4 d + acclimation; closed aquaria; T not in the paper)")
fig = [("coalfish", 1020, 47.5, "Fig 3, steady points 46-48"),
       ("coalfish", 230, 58.5, "Fig 4, steady points 56-63"),
       ("cod", 1750, 36.5, "Fig 1, steady points 33-40"),
       ("cod", 280, 51.0, "Fig 2, steady points 50-53")]
for sp, g, ml, note in fig:
    mg = ml * ML_TO_MG
    print(f"  {sp:8s} {g:5d} g: {ml:5.1f} ml = {mg:5.1f} mg O2/kg/h ({note})")
# pooled regression check: log10(ml O2/h) + 1 = 0.73 log10(g) + 0.52 (corrigendum: ordinate is log ml/h (+1))
for g in (230, 1020, 1200):
    mlh = 10 ** (0.73 * math.log10(g) + 0.52 - 1.0)
    print(f"  pooled regression at {g:5d} g: {mlh:5.1f} ml/h = {mlh/(g/1000):5.1f} ml/kg/h "
          f"= {mlh/(g/1000)*ML_TO_MG:5.1f} mg/kg/h")
print("  coalfish 1020 g to the box (1.2 kg, 8.37 C) for assumed measurement temperatures:")
base = to_mass(47.5 * ML_TO_MG, 1.02)
for t in (7.0, 8.0, 10.0, 12.0):
    r = to_T(base, t)
    print(f"    T {t:4.1f} C: {r:5.1f} mg/kg/h = {mj_per_tick(r):4.2f} MJ/t/tick = {mj_per_tick(r)/RM:4.2f} x RM")
print()

# 2. Steinhausen et al. 2005 SMR (snippet; T and mass unknown)
print("2. Steinhausen 2005 SMR 58.6 (saithe) / 59.2 (whiting) mg/kg/h [S], T unknown")
for t in (8.0, 10.0, 12.0, 14.0):
    r = to_T(58.6, t)
    print(f"    if T {t:4.1f} C: {r:5.1f} mg/kg/h = {mj_per_tick(r):4.2f} MJ/t/tick = {mj_per_tick(r)/RM:4.2f} x RM")
t_lib = T_MODEL + 10 * math.log(58.6 / (3.5 / mj_per_tick(1))) / math.log(Q10)
print(f"  the library's saithe 3.5 MJ/t/tick equals 58.6 measured at {t_lib:.1f} C (Q10 {Q10})")
# mass sensitivity: tunnel fish of assumed 0.25 kg (30 cm, [J] from COT 0.14 at Uopt), scaled to 1.2 kg
b_coal = math.log(47.5 / 58.5) / math.log(1020 / 230)
print(f"  coalfish-implied mass-specific slope (Sundnes Figs 3-4): {b_coal:.3f}")
print("  [J] if the tunnel fish were 0.25 kg, scaled to 1.2 kg and 8.37 C (x RM):")
for t in (8.0, 10.0, 12.0, 14.0):
    row = []
    for b in (B_SPEC, b_coal):
        r = to_mass(to_T(58.6, t), 0.25, b=b)
        row.append(f"b {b:+.2f}: {mj_per_tick(r):4.2f} MJ ({mj_per_tick(r)/RM:4.2f})")
    print(f"    T {t:4.1f} C: " + "; ".join(row))
p30 = 0.14 * 9.81 * 1.4 * 0.30
print(f"  COT 0.14 J/N/m at 1.4 BL/s, 30 cm: {p30*3600/J_PER_MG:5.0f} mg/kg/h = {p30*3600/J_PER_MG/58.6:.1f} x 58.6")
print()

# 3. Spurdog, Brett & Blackburn 1978, 10 C, 1.85-2.06 kg
print("3. Spurdog (Brett & Blackburn 1978; 10 C, ~2 kg)")
for lab, v in (("resting", 32.4), ("routine", 49.2), ("active", 88.4)):
    r = to_T(v, 10.0)
    print(f"  {lab:8s} {v:5.1f} -> 8.37 C {r:5.1f} mg/kg/h = {mj_per_tick(r):4.2f} MJ/t/tick")
print()

# 4. Swimming speeds against Uopt and Ums
print("4. Speeds (m/s and BL/s at 41 and 50 cm)")
for lab, u in (("Broell 2015 mesocosm steady, 9 C", 0.41),
               ("Pedersen 2001 field mean", 1.05), ("Pedersen 2001 field median", 0.93)):
    print(f"  {lab:32s} {u:4.2f} m/s = {u/0.41:4.2f} BL/s (41 cm), {u/0.50:4.2f} BL/s (50 cm)")
for lab, u in (("Pedersen 2001 25-29 cm day", 0.72), ("Pedersen 2001 25-29 cm night", 1.08)):
    print(f"  {lab:32s} {u:4.2f} m/s = {u/0.27:4.2f} BL/s (27 cm)")
print("  Uopt 1.4 BL/s at 50 cm = 0.70 m/s; He & Wardle Ums 2.2 BL/s at 50 cm = 1.10 m/s (14.4 C)")
# cost of cruising at Uopt from COT 0.14 J/N/m (snippet), 50 cm / 1.2 kg
p = 0.14 * 9.81 * 0.70            # W/kg
print(f"  COT 0.14 J/N/m at 0.70 m/s: {p:.3f} W/kg = {p*3600/J_PER_MG:5.0f} mg/kg/h (T of the tunnel unknown)")
# illustrative exponential speed-cost MO2 = SMR exp(U/Uopt) (judgement form; gives e x SMR at Uopt)
for lab, ubl in (("Broell 0.41 m/s at 50 cm", 0.82), ("Broell 0.41 m/s at 41 cm", 1.0),
                 ("Pedersen median at 50 cm", 1.86)):
    print(f"  [J] exp(U/Uopt) multiplier, {lab}: {math.exp(ubl/1.4):4.2f} x SMR while swimming")

"""Juvenile plaice field response vs the model's infauna pair on an attack-rate basis (B2, 2026-12-01).

X = a h B is not transferable between a 4-8 cm plaice at 15-18 C and the adult benthivore group at 7.4 C:
h = 1/Cmax per tonne, and the juvenile's mass-specific Cmax is several times higher. So compare a:
  a_field = 1 / (h_juv B50),  B50 the half-saturation of total macrofauna (t WW km-2, literature.md / DEB fit),
  h_juv = 1 / (Cmax_juv per 6-h tick, t prey WW / t fish)  [J: 0-group plaice Cmax 8-15 % BW/d wet food at 15-18 C]
against the model's infauna pair per tonne of TOTAL infauna: a_model x exposed share (0.2).
Not corrected (judgement, opposite signs): per-tonne search rate of a 6 cm vs 30 cm fish (~1/L: juvenile a higher),
temperature (q10 1.6: juvenile a x~1.5), tidal access of intertidal flats (~half the time submerged: field a lower).
Usage: python3 -I a_basis.py
"""
a_model, exposed, h_model = 0.0256, 0.2, 111.9
print(f"model infauna pair: a {a_model} per t exposed infauna -> {a_model*exposed:.4f} km2 / t / tick per t total infauna; "
      f"Cmax 1/h = {1/h_model:.4f} t/t/tick = {400/h_model:.2f} % BW/d")
for cmax in (8.0, 15.0):
    h_juv = 1.0 / (cmax / 100 / 4)
    for B50 in (13.0, 22.0, 40.0):
        a_f = 1.0 / (h_juv * B50)
        print(f"Cmax_juv {cmax:4.1f} %/d (h {h_juv:5.1f}) B50 {B50:4.0f} t/km2: a_field {a_f:.5f}; "
              f"model/field {a_model*exposed/a_f:5.1f}; juvenile X at B50-scaled h vs adult h: x{h_model/h_juv:.1f}")

"""Section 352: the porpoises' max_energy_reserve ME from the field blubber cycle (user: "Ja, harled och visa forst").
ME (MJ per tonne of body mass) = mobilisable blubber lipid at the winter maximum + the protein phase 250 (323):
  lipid = S_win x (1 - t_struct / t_win) x L x 39.3 MJ/kg x 1000
S_win winter blubber share of body mass, t_struct / t_win the structural (emaciated) blubber thickness over the
winter maximum (blubber mass taken proportional to thickness [J]), L lipid fraction of blubber, 39.3 MJ/kg lipid.
Floor: the seasonal swing healthy animals draw every year (10 kg blubber on 56 kg, Rojano-Donate 2018) must be
mobilisable without starving. Then the model's reserve walk (porpoise_months.py: Jan-May draw-down 6 197 MJ/t at
T = 1, design prey) from a full reserve. Usage: python3 -I porpoise_reserve.py"""
LIP = 39.3
cases = {  # S_win, t_struct/t_win, L, source
    'low':     (0.31, 12 / 24.5, 0.83, 'S Lockyer 1995 low end; ratio SEAMARCO emaciated 12 / Feb-Mar 24.5 mm; L 0.83'),
    'central': (20 / 56, 10.5 / 28.0, 0.85, 'S Rojano-Donate 20 kg on 56 kg; ratio starved 9-12 / mid of 24.5-38; L 0.85'),
    'high':    (0.45, 10.0 / 38.0, 0.87, 'S Lockyer 1995 high end; ratio starved 10 / Rojano 38 mm; L 0.87'),
}
floor = 10 / 56 * 0.85 * LIP * 1000
draw = 6197.0
print(f'seasonal-swing floor (10 kg on 56 kg, L 0.85): lipid {floor:.0f} MJ/t -> ME >= {floor + 250:.0f}')
print(f'model ME today 2800 (u 0.089, usable 2551); Jan-May draw-down at T = 1: {draw:.0f} MJ/t')
for k, (s, r, l, src) in cases.items():
    lipid = s * (1 - r) * l * LIP * 1000
    me = max(lipid, floor) + 250; u = 250 / me
    low = 1 - draw / me
    print(f'{k:8s} lipid {lipid:6.0f} -> ME {me:6.0f}, u {u:.3f}, usable {me - 250:6.0f}; fill after the Jan-May '
          f'draw-down from full {low:5.2f} ({"above" if low > u else "BELOW"} u)   [{src}]')

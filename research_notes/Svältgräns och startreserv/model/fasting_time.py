"""Days to 50 % and 95 % biomass loss for a fish group fasting at rest, in the engine's own
starvation law: s falls by RM / ME per tick (the starvation loss takes the reserve pro rata, so it
does not move s); below u, B loses starve_rate (u - s) per tick; at s = 0 the cost vanishes.
Start fill s0 = 0.7 (the inference start). Run: python3 fasting_time.py"""
import math

def days(me, rm, u, sr, s0=0.7):
    s, b, t, out = s0, 1.0, 0, {}
    while b > 0.05 and t < 1460 * 5:
        s = max(0.0, s - rm / me)
        if s < u:
            b *= 1 - sr * (u - s)
        t += 1
        if b <= 0.5 and 50 not in out:
            out[50] = t / 4
    out[95] = t / 4
    return out.get(50, float('nan')), out[95]

G = {  # ME, RM, u today, sr today, u field, field fasting target (days), source
    'planktivorous_fish': (4990, 8.0, 0.2, 0.025, 0.079, '30-90 (46); herring low-fat ~half alive at 78'),
    'benthivorous_fish': (1800, 3.33, 0.5, 0.010, 0.078, '181 (params; cod 84+ no deaths, plaice 180-200)'),
    'whiting': (2000, 3.87, 0.5, 0.0099, 0.070, '201 (AmP DEB)'),
    'predatory_fish': (2000, 3.29, 0.5, 0.0079, 0.070, '132 saithe (AmP DEB)'),
    'mackerel': (6980, 4.59, 0.5, 0.0067, 0.057, '-'),
}
print(f"{'group':20s} {'today 50/95 d':>15s} {'field u, today sr':>18s} {'field u, sr kept T95':>22s}  target")
for g, (me, rm, u0, sr0, uf, tgt) in G.items():
    a = days(me, rm, u0, sr0)
    b = days(me, rm, uf, sr0)
    lo, hi = 1e-5, 1.0                      # sr at the field u with today's 95 % time
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if days(me, rm, uf, mid)[1] > a[1]:
            lo = mid
        else:
            hi = mid
    c = days(me, rm, uf, hi)
    print(f"{g:20s} {a[0]:6.0f}/{a[1]:6.0f}   {b[0]:6.0f}/{b[1]:6.0f}      sr {hi:.4f}: {c[0]:4.0f}/{c[1]:4.0f}  {tgt}")

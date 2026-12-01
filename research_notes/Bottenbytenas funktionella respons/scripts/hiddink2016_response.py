"""Field functional response of plaice and dab on bed prey, Kattegat (Hiddink et al. 2016, J Appl Ecol 53).

Stomach fullness per station (% body weight, stomachs with contents) is DIGITISED from Fig. 7c/d
(papers/hiddink2016/img9-000.jpg; blob centres, axes from the tick labels: x = (px - x0)/45.4,
y = (820.7 - py)/504; overlapping points read by eye) [D, digitised]. Prey per station is recomputed
from the Dryad infauna (doi 10.5061/dryad.04dv4): individuals < 0.20 g WW (plaice prey) and < 0.63 g
(dab prey), g per 0.1 m2 over the grabs - this reproduces Fig. 4b/c exactly. Consumers P = plaice + dab
+ long rough dab + Nephrops kg per haul (the paper's Fig. 5e measure; from the Hinz 2017 Dryad catches,
"Mattnad hos bottenbyten"/tables/kattegat_stations.csv).

Points are matched to stations by trawling frequency; ties (A/M 0.4, B/D 1.5, I/N 4.5, G/H 4.6) are
enumerated and every fit is reported as the range over all assignments. Fullness of a fish with a
constant evacuation rate is proportional to its feeding rate, so the slope of ln fullness on ln B is the
elasticity of intake, 1/(1+X) under Holling II (a negative slope has no Holling reading).
Part 2 (after review): intake index = fullness x (1 - fraction empty) (Fig. 7a/b digitised the same way,
y = (401.5 - py)/632); fits with trawling (swept) as a covariate; leave-one-out; between-grab reliability of
ln B (attenuation of the slope by measurement error in the station prey means).
Usage: python3 -I hiddink2016_response.py <infauna_csv> <kattegat_stations.csv>
"""
import sys, csv, itertools, collections
import numpy as np

inf_csv, st_csv = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(inf_csv, encoding='latin-1')))
grabs = collections.defaultdict(set); b20 = collections.Counter(); b63 = collections.Counter()
for x in rows:
    st = x['STATION'].strip()
    try:
        n = float(x['NO.'] or 0); w = float(x['WEIGHT (G)'] or 0)
    except ValueError:
        continue
    grabs[st].add(x['GRAB'].strip())
    iw = w / n if n > 0 else w
    if iw < 0.20: b20[st] += w
    if iw < 0.63: b63[st] += w
prey = {'plaice': {s: 10 * b20[s] / len(grabs[s]) for s in grabs if s.isalpha()},   # g/m2 = t/km2
        'dab': {s: 10 * b63[s] / len(grabs[s]) for s in grabs if s.isalpha()}}
P = {r['station']: float(r['P_consumers_kg_haul']) for r in csv.DictReader(open(st_csv))}

# digitised fullness (% BW); tuples of (candidate stations, value list) for tie groups
FULL = {
    'plaice': [(('R',), [0.243]), (('L',), [0.224]), (('P',), [0.197]), (('J',), [0.164]), (('C',), [0.164]),
               (('F',), [0.102]), (('D',), [0.060]), (('A', 'M'), [0.122, 0.097]),
               (('I', 'N', 'G', 'H'), [0.211, 0.165, 0.150, 0.150])],
    'dab': [(('E',), [0.360]), (('C',), [0.170]), (('F',), [0.420]), (('P',), [0.680]), (('L',), [0.416]),
            (('R',), [0.219]), (('J',), [0.599]), (('A', 'M'), [0.330, 0.310]), (('B', 'D'), [0.440, 0.309]),
            (('I', 'N'), [0.405, 0.369]), (('G', 'H'), [0.532, 0.300])],
}
# The 0.211 plaice point sits at x 4.52 (I or N, both 4.5); the three overlapping ones at 4.6-4.65.
ALLOWED = {('I', 'N', 'G', 'H'): lambda perm: perm[0] in ('I', 'N')}


def assignments(sp):
    groups = FULL[sp]
    opts = []
    for cands, vals in groups:
        ps = [p for p in itertools.permutations(cands) if ALLOWED.get(cands, lambda q: True)(p)]
        opts.append([dict(zip(p, vals)) for p in ps])
    for combo in itertools.product(*opts):
        d = {}
        for c in combo: d.update(c)
        yield d


T975 = {11: 2.201, 12: 2.179, 13: 2.160, 10: 2.228, 9: 2.262}


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta; dof = len(y) - X.shape[1]
    cov = res @ res / dof * np.linalg.inv(X.T @ X)
    r2 = 1 - res @ res / np.sum((y - y.mean()) ** 2)
    return beta, np.sqrt(np.diag(cov)), dof, r2


for sp in ('plaice', 'dab'):
    lab = '< 0.20 g' if sp == 'plaice' else '< 0.63 g'
    fits = collections.defaultdict(list)
    for d in assignments(sp):
        st = sorted(d)
        f = np.log([d[s] for s in st]); B = np.log([prey[sp][s] for s in st]); C = np.log([P[s] for s in st])
        one = np.ones(len(st))
        for name, X in (('ln B', np.column_stack([one, B])), ('ln P', np.column_stack([one, C])),
                        ('ln B/P', np.column_stack([one, B - C])), ('ln B + ln P', np.column_stack([one, B, C]))):
            b, se, dof, r2 = ols(X, f)
            t = T975.get(dof, 2.2)
            fits[name].append((b[1:], se[1:] * t, r2))
    st = sorted(next(assignments(sp)))
    Bv = [prey[sp][s] for s in st]; Pv = [P[s] for s in st]
    print(f"== {sp}: {len(st)} stations, prey {lab} {min(Bv):.0f}-{max(Bv):.0f} t/km2 (x{max(Bv)/min(Bv):.1f}), "
          f"consumers {min(Pv):.1f}-{max(Pv):.1f} kg/haul (x{max(Pv)/min(Pv):.1f}); "
          f"fullness {min(v for _, vs in FULL[sp] for v in vs):.2f}-{max(v for _, vs in FULL[sp] for v in vs):.2f} % BW; "
          f"{len(fits['ln B'])} tie assignments")
    for name, L in fits.items():
        k = len(L[0][0])
        for j in range(k):
            sl = [x[0][j] for x in L]; ci = [x[1][j] for x in L]; r2 = [x[2] for x in L]
            lo = min(s - c for s, c in zip(sl, ci)); hi = max(s + c for s, c in zip(sl, ci))
            term = name if k == 1 else name.split(' + ')[j]
            print(f"  ln fullness ~ {name:12s} [{term}]: slope {min(sl):+.2f} .. {max(sl):+.2f} "
                  f"(widest 95 % CI {lo:+.2f} .. {hi:+.2f}); R2 {min(r2):.2f}-{max(r2):.2f}")


# ---------------- part 2 ----------------
EMPTY = {
    'plaice': [(('F',), [0.385]), (('L',), [0.235]), (('J',), [0.222]), (('R',), [0.334]), (('D',), [0.150]),
               (('P',), [0.058]), (('C',), [0.0]), (('A', 'M'), [0.307, 0.0]), (('I', 'N'), [0.199, 0.100]),
               (('G', 'H'), [0.110, 0.052])],
    'dab': [(('C',), [0.421]), (('R',), [0.300]), (('E',), [0.262]), (('J',), [0.210]), (('P',), [0.210]),
            (('F',), [0.100]), (('L',), [0.0]), (('B', 'D'), [0.524, 0.0]), (('A', 'M'), [0.350, 0.052]),
            (('G', 'H'), [0.100, 0.0]), (('I', 'N'), [0.049, 0.0])],
}
SW = {r['station']: float(r['swept_per_yr']) for r in csv.DictReader(open(st_csv))}


def emp_assign(sp):
    opts = [[dict(zip(p, vals)) for p in itertools.permutations(c)] for c, vals in EMPTY[sp]]
    for combo in itertools.product(*opts):
        d = {}
        for c in combo: d.update(c)
        yield d


# between-grab reliability of ln (station mean prey)
per_grab = {'plaice': collections.defaultdict(collections.Counter), 'dab': collections.defaultdict(collections.Counter)}
for x in rows:
    st = x['STATION'].strip(); g = x['GRAB'].strip()
    if not st.isalpha():
        continue
    try:
        n = float(x['NO.'] or 0); w = float(x['WEIGHT (G)'] or 0)
    except ValueError:
        continue
    iw = w / n if n > 0 else w
    if iw < 0.20: per_grab['plaice'][st][g] += w
    if iw < 0.63: per_grab['dab'][st][g] += w
REL = {}
for sp in ('plaice', 'dab'):
    sts = sorted({s for c, _ in FULL[sp] for s in c})
    err = []
    lnm = []
    for s in sts:
        v = np.array([per_grab[sp][s].get(g, 0.0) for g in grabs[s]])
        m = v.mean(); se = v.std(ddof=1) / np.sqrt(len(v))
        err.append((se / m) ** 2); lnm.append(np.log(m))
    var_obs = np.var(lnm, ddof=1); var_err = float(np.mean(err))
    REL[sp] = max(1 - var_err / var_obs, 0.05)
    print(f"\n{sp}: between-grab error variance of ln mean prey {var_err:.3f} vs between-station {var_obs:.3f}: "
          f"reliability {REL[sp]:.2f} (slope on ln B attenuated by this factor)")

print("\n== intake index = fullness x (1 - empty); ranges over all tie assignments of both panels")
for sp in ('plaice', 'dab'):
    res = collections.defaultdict(list)
    for fd in assignments(sp):
        for ed in emp_assign(sp):
            st = sorted(fd)
            y = np.log([fd[s] * (1 - ed[s]) for s in st])
            B = np.log([prey[sp][s] for s in st]); C = np.log([P[s] for s in st]); S = np.array([SW[s] for s in st])
            one = np.ones(len(st))
            for name, X in (('ln B', np.column_stack([one, B])), ('ln B + swept', np.column_stack([one, B, S])),
                            ('ln B + ln P', np.column_stack([one, B, C])), ('swept', np.column_stack([one, S])),
                            ('ln B/P', np.column_stack([one, B - C]))):
                b, se, dof, r2 = ols(X, y)
                res[name].append((b[1], se[1] * T975.get(dof, 2.2), r2))
            # leave-one-out on ln B + swept
            for k in range(len(st)):
                keep = [i for i in range(len(st)) if i != k]
                X = np.column_stack([one[keep], B[keep], S[keep]])
                b, se, dof, r2 = ols(X, y[keep])
                res['LOO ln B + swept'].append((b[1], se[1] * T975.get(dof, 2.2), r2))
    for name, L in res.items():
        sl = [x[0] for x in L]; hi = max(x[0] + x[1] for x in L); lo = min(x[0] - x[1] for x in L)
        r2 = [x[2] for x in L]
        extra = ''
        if name.startswith('ln B') or name.startswith('LOO'):
            hic = hi / REL[sp]
            Xb = (1 / hic - 1) if 0 < hic < 1 else 0.0
            extra = f"; upper CI / reliability {hic:+.2f} -> X >= {Xb:.1f}"
        print(f"  {sp:6s} ~ {name:16s}: first slope {min(sl):+.2f} .. {max(sl):+.2f} (widest CI {lo:+.2f} .. {hi:+.2f}), "
              f"R2 {min(r2):.2f}-{max(r2):.2f}{extra}")

"""Section 352: harbour porpoise density by month in and around the model box from Waggitt et al. 2020 (J. Appl.
Ecol. 57: 253-269, doi:10.1111/1365-2664.13525; data doi:10.5061/dryad.mw6m905sz): monthly fitted / lower / upper
animals per km2 on a 10 km UTM30N grid (1980-2018 surveys pooled). Box = the 60 x 60 km grid of coordinates.txt
(57.81-58.31 N, 10.07-11.15 E; SWEREF square read as a lat/lon rectangle, [J]); 'ring' = the box +- 50 km. Lat/lon
-> UTM zone 30 (CM -3 E) by the Krueger series (Karney 2011 truncation, mm-level). Usage: python3 -I waggitt_box.py"""
import math, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'waggitt2020', 'ascii')

def utm(lat, lon, lon0=-3.0, k0=0.9996, a=6378137.0, f=1 / 298.257223563):
    n = f / (2 - f); A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16, 13 * n ** 2 / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    phi, lam = math.radians(lat), math.radians(lon - lon0)
    e = math.sqrt(f * (2 - f))
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi, eta = math.atan2(t, math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    E = 500000 + k0 * A * (eta + sum(al[j] * math.cos(2 * (j + 1) * xi) * math.sinh(2 * (j + 1) * eta) for j in range(3)))
    N = k0 * A * (xi + sum(al[j] * math.sin(2 * (j + 1) * xi) * math.cosh(2 * (j + 1) * eta) for j in range(3)))
    return E, N

def load(kind, m):
    p = os.path.join(D, kind, f'MERP_EUR_HarbourPorpoise{kind}_{m:02d}_EUROPE_UTM30N.asc')
    hdr = {}
    with open(p) as fh:
        for _ in range(6):
            k, v = fh.readline().split(); hdr[k.upper()] = float(v)
    g = np.loadtxt(p, skiprows=6)
    g[g == hdr['NODATA_VALUE']] = np.nan
    return g, hdr

def cells(hdr, lat0, lat1, lon0, lon1, step=2.0):
    """Grid indices of the 10 km cells hit by a 2 km sample of the lat/lon rectangle (cell weight = samples)."""
    out = {}
    nlat = int((lat1 - lat0) * 111 / step) + 1; nlon = int((lon1 - lon0) * 111 * math.cos(math.radians(lat0)) / step) + 1
    for la in np.linspace(lat0, lat1, nlat):
        for lo in np.linspace(lon0, lon1, nlon):
            E, N = utm(la, lo)
            c = int((E - hdr['XLLCORNER']) // hdr['CELLSIZE'])
            r = int(hdr['NROWS'] - 1 - (N - hdr['YLLCORNER']) // hdr['CELLSIZE'])
            out[(r, c)] = out.get((r, c), 0) + 1
    return out

M = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split()
_, H = load('Fitted', 1)
areas = {'box': (57.81, 58.31, 10.07, 11.15),
         'box +-50 km': (57.36, 58.76, 9.22, 12.00),
         'Skagerrak 57.5-59 N, 8-11 E': (57.5, 59.0, 8.0, 11.0)}
for name, (a0, a1, o0, o1) in areas.items():
    W = cells(H, a0, a1, o0, o1)
    print(f'\n{name}: {len(W)} grid cells (10 km)')
    rows = {}
    for kind in ('Fitted', 'Lower', 'Upper'):
        v = []
        for m in range(1, 13):
            g, _ = load(kind, m)
            vals = np.array([g[r, c] for (r, c) in W]); w = np.array([W[k] for k in W], float)
            ok = np.isfinite(vals)
            v.append((vals[ok] * w[ok]).sum() / w[ok].sum() if ok.any() else np.nan)
        rows[kind] = np.array(v)
        print(f'  {kind:6s} /km2  ' + ' '.join(f'{x:5.2f}' for x in v))
    f = rows['Fitted']
    print(f'  fitted / July  ' + ' '.join(f'{x / f[6]:5.2f}' for x in f))
    print(f'  fitted / mean  ' + ' '.join(f'{x / f.mean():5.2f}' for x in f))
    print('                 ' + ' '.join(f'{m:>5s}' for m in M))

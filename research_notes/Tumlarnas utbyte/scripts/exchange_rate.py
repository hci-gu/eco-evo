"""Exchange rate of harbour porpoises through a fixed 60 x 60 km square.

Own calculation. Reads no downloaded file; every field input is typed in below with
its source (see ../evidence.md). Run with:  python3 -I exchange_rate.py

Part 1  continuum checks (D = 1, side L = 1):
        uniform-start mean exit time of a square with absorbing edges
        (finite differences + eigen-series + Brownian Monte Carlo), slowest
        eigenvalue lambda_1 (finite differences vs 2 pi^2), and the
        non-absorbing occupancy F(t) of walkers started uniformly in the square.
Part 2  daily-step walkers built from measured North Sea harbour porpoise
        movement (Stalder et al. 2020 state-space steps), checked against the
        DEPONS tag statistics (SR705 Figs 3.2 and 3.8), then:
          (a) 1 / mean exit time        (gross turnover of individuals)
          (b) lambda_1 from the survival tail (box emptying, absorbing edges)
          (c) e-fold of F(t) without absorption (decay of a box-only deficit
              when animals may return; the net relaxation of the box total)
"""
import numpy as np
from scipy.sparse import diags, identity, kron
from scipy.sparse.linalg import spsolve, eigsh
from scipy.special import erf

rng = np.random.default_rng(20261206)
L_BOX = 60.0  # km
DAYS_PER_YEAR = 365.25

# --------------------------------------------------------------------------------------
# Part 1: continuum constants
# --------------------------------------------------------------------------------------

def fd_square(n):
    """Mean exit time (uniform start) and lambda_1 of the unit square, D = 1."""
    h = 1.0 / (n + 1)
    t1 = diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)) / h**2
    eye = identity(n)
    lap = (kron(t1, eye) + kron(eye, t1)).tocsc()
    t = spsolve(-lap, np.ones(n * n))
    # area mean: trapezoid over the closed square (T = 0 on the edge)
    tt = np.zeros((n + 2, n + 2))
    tt[1:-1, 1:-1] = t.reshape(n, n)
    w = np.ones(n + 2)
    w[0] = w[-1] = 0.5
    mean_t = (w[:, None] * w[None, :] * tt).sum() * h * h
    lam = eigsh(-lap, k=1, sigma=0, which="LM", return_eigenvectors=False)[0]
    return mean_t, lam


def series_mean_exit(mmax=401):
    m = np.arange(1, mmax + 1, 2, dtype=float)
    mm, nn = np.meshgrid(m, m)
    return (64.0 / np.pi**6 * 1.0 / (mm**2 * nn**2 * (mm**2 + nn**2))).sum()


def brownian_mc_exit(n=20000, dt=2e-5):
    x = rng.random((n, 2))
    alive = np.ones(n, bool)
    t_exit = np.zeros(n)
    t = 0.0
    s = np.sqrt(2 * dt)
    while alive.any():
        t += dt
        idx = np.flatnonzero(alive)
        x[idx] += s * rng.standard_normal((idx.size, 2))
        out = ((x[idx] < 0) | (x[idx] > 1)).any(axis=1)
        t_exit[idx[out]] = t
        alive[idx[out]] = False
    return t_exit.mean(), t_exit.std() / np.sqrt(n)


def occupancy_1d(tau):
    """Share of 1D walkers, uniform in [0,1] at 0, inside [0,1] at time tau (D = 1, free)."""
    s = 2.0 * np.sqrt(tau)
    a = 1.0 / s
    return erf(a) - (1.0 - np.exp(-a * a)) / (a * np.sqrt(np.pi))


def efold(times, f):
    i = np.flatnonzero(f <= np.exp(-1.0))
    if i.size == 0:
        return np.nan
    j = i[0]
    if j == 0:
        return times[0]
    # log-linear interpolation
    t0, t1 = times[j - 1], times[j]
    f0, f1 = np.log(f[j - 1]), np.log(f[j])
    return t0 + (-1.0 - f0) * (t1 - t0) / (f1 - f0)


def part1():
    print("=" * 88)
    print("PART 1  Continuum checks, unit square, D = 1 (results scale as L^2 / D)")
    print("=" * 88)
    ser = series_mean_exit()
    print(f"eigen-series  <T> D/L^2 = 64/pi^6 sum_odd 1/(m^2 n^2 (m^2+n^2)) = {ser:.5f}")
    res = []
    for n in (100, 200, 400):
        mt, lam = fd_square(n)
        res.append((n, mt, lam))
        print(f"finite diff n={n:4d}:  <T> D/L^2 = {mt:.5f}   lambda_1 L^2/D = {lam:.4f}")
    print(f"2 pi^2 = {2*np.pi**2:.4f}")
    mc, se = brownian_mc_exit()
    print(f"Brownian Monte Carlo (dt 2e-5, 20 000 walkers): <T> D/L^2 = {mc:.4f} +- {se:.4f}"
          " (discrete monitoring overestimates slightly)")
    c_t = ser
    print(f"=> 1/<T> = {1/c_t:.2f} D/L^2 ;  lambda_1 = {2*np.pi**2:.2f} D/L^2 ;"
          f"  lambda_1 <T> = {2*np.pi**2*c_t:.3f}")
    # non-absorbing occupancy of the square (product of two 1D factors)
    taus = np.logspace(-3, 1, 4000)
    f2 = occupancy_1d(taus) ** 2
    te = efold(taus, f2)
    th = taus[np.flatnonzero(f2 <= 0.5)[0]]
    # check by Monte Carlo
    x = rng.random((200000, 2))
    tau_chk = te
    xx = x + np.sqrt(2 * tau_chk) * rng.standard_normal(x.shape)
    fin = ((xx >= 0) & (xx <= 1)).all(axis=1).mean()
    print(f"non-absorbing occupancy F(t): half-time = {th:.4f} L^2/D, e-fold = {te:.4f} L^2/D"
          f" (MC check F(e-fold) = {fin:.4f}, expect {np.exp(-1):.4f})")
    print(f"   equivalent rate 1/e-fold = {1/te:.2f} D/L^2 ; tail F ~ L^2/(4 pi D t) (power law)")
    for tt in (0.035, 0.1, 0.3, 1.0, 3.0):
        print(f"   F({tt:5.3f} L^2/D) = {occupancy_1d(tt)**2:.4f}")
    return c_t, te

# --------------------------------------------------------------------------------------
# Part 2: field-parameterised daily walkers
# --------------------------------------------------------------------------------------
# Stalder et al. 2020 Fig. 2a (figure read, +-1-2 km): mean daily net displacement between
# state-space daily positions, by state; mode in brackets.
#   AR 11 km/d (mode ~3.5), U 32 km/d (mode ~28), D 57 km/d (mode ~51)
# Share of daily positions: AR 0.809, D 0.060, U 0.131 (text).
# Directional persistence gamma: D 0.994, AR 0.0016 (text) -> AR turns uniform.
# Step lengths drawn from gamma distributions with these mean and mode.

def gamma_from_mean_mode(mean, mode):
    k = 1.0 / (1.0 - mode / mean)
    return k, mean / k


STEP = {0: gamma_from_mean_mode(11.0, 3.5), 1: gamma_from_mean_mode(32.0, 28.0),
        2: gamma_from_mean_mode(57.0, 51.0)}
PI = np.array([0.809, 0.131, 0.060])
TURN_SD = {1: np.deg2rad(60.0), 2: np.deg2rad(10.0)}  # [J]: U moderately, D strongly persistent


def mean_sq_step(state):
    k, th = STEP[state]
    return k * th**2 + (k * th) ** 2


class Walker:
    """Three-state daily walker.

    Bouts: AR <-> travel (U or D); a travel bout always returns to AR [J].
    Bout lengths geometric with means b_U, b_D (unmeasured, scanned) and
    b_AR = pi_AR / (f_U + f_D), f = pi / b, so the long-run shares are Stalder's.
    mode 'free'  : AR steps uniform in direction, no home-range pull.
    mode 'patch' : AR days pulled to a patch centre, x <- x + step - (1 - rho)(x - c);
                   the centre is reset to the position at the end of each travel bout.
    mode 'fixed' : AR steps only, pulled to a fixed centre (no travel, no reset).
    """

    def __init__(self, mode="free", b_u=1.5, b_d=2.0, rho=1.0, step_scale=1.0, pi=None):
        self.mode, self.rho, self.scale = mode, rho, step_scale
        self.pi = PI if pi is None else np.asarray(pi, float) / np.sum(pi)
        f_u, f_d = self.pi[1] / b_u, self.pi[2] / b_d
        self.b = np.array([self.pi[0] / (f_u + f_d), b_u, b_d])
        self.p_to_u = f_u / (f_u + f_d)

    def init(self, n):
        if self.mode == "fixed":
            st = np.zeros(n, int)
        else:
            st = rng.choice(3, size=n, p=self.pi)
        return dict(x=np.zeros((n, 2)), c=np.zeros((n, 2)), s=st,
                    h=rng.uniform(0, 2 * np.pi, n))

    def step(self, w):
        n = w["s"].size
        s = w["s"]
        # state transitions (before the move of the day)
        if self.mode != "fixed":
            leave = rng.random(n) < 1.0 / self.b[s]
            new = s.copy()
            ar_leave = leave & (s == 0)
            to_u = rng.random(n) < self.p_to_u
            new[ar_leave & to_u] = 1
            new[ar_leave & ~to_u] = 2
            tr_leave = leave & (s > 0)
            new[tr_leave] = 0
            if self.mode == "patch":
                w["c"][tr_leave] = w["x"][tr_leave]
            # a new travel bout starts on a random heading
            start = (new > 0) & (s == 0)
            w["h"][start] = rng.uniform(0, 2 * np.pi, start.sum())
            s = new
            w["s"] = s
        lengths = np.empty(n)
        for k in (0, 1, 2):
            m = s == k
            if m.any():
                kk, th = STEP[k]
                lengths[m] = rng.gamma(kk, th, m.sum()) * self.scale
        ar = s == 0
        w["h"][ar] = rng.uniform(0, 2 * np.pi, ar.sum())
        for k in (1, 2):
            m = s == k
            w["h"][m] += rng.normal(0, TURN_SD[k], m.sum())
        d = np.stack([np.cos(w["h"]), np.sin(w["h"])], axis=1) * lengths[:, None]
        if self.mode in ("patch", "fixed"):
            pull = np.zeros_like(d)
            pull[ar] = -(1.0 - self.rho) * (w["x"][ar] - w["c"][ar])
            d = d + pull
        w["x"] = w["x"] + d
        return d


def burn(walker, n, days=200):
    w = walker.init(n)
    for _ in range(days):
        walker.step(w)
    # translate: keep offset to centre and internal state, position set by caller
    w["off"] = w["x"] - w["c"]
    return w


def place_uniform(w, half=L_BOX / 2):
    n = w["s"].size
    x0 = rng.uniform(-half, half, (n, 2))
    w["c"] = x0 - w["off"]
    w["x"] = x0.copy()
    return w


def track_stats(walker, n=4000, days=100):
    """100-day statistics comparable with DEPONS SR705 Fig. 3.8 (median over tracks)."""
    w = burn(walker, n)
    w = place_uniform(w)
    x0 = w["x"].copy()
    cum = np.zeros(n)
    maxnsd = np.zeros(n)
    for _ in range(days - 1):  # 100 daily positions
        d = walker.step(w)
        cum += np.hypot(d[:, 0], d[:, 1])
        maxnsd = np.maximum(maxnsd, ((w["x"] - x0) ** 2).sum(axis=1))
    return np.median(cum), np.median(maxnsd)


def ars30_meannsd(walker, n=4000):
    """Median over tracks of mean NSD over 30 daily positions of area-restricted search only
    (SR705 Fig. 3.2): AR steps only, started from the stationary AR offset."""
    if walker.mode == "free":
        ar_only = Walker("fixed", rho=1.0)
    else:
        ar_only = Walker("fixed", rho=walker.rho)
    w = burn(ar_only, n, days=300)
    x0 = w["x"].copy()
    acc = np.zeros(n)
    for _ in range(29):
        ar_only.step(w)
        acc += ((w["x"] - x0) ** 2).sum(axis=1)
    return np.median(acc / 30.0)


def msd_d(walker, n=4000, ts=(1, 3, 10, 30, 100)):
    w = burn(walker, n)
    x0 = w["x"].copy()
    out = {}
    for t in range(1, max(ts) + 1):
        walker.step(w)
        if t in ts:
            out[t] = ((w["x"] - x0) ** 2).sum(axis=1).mean() / (4.0 * t)
    return out


def box_rates(walker, n=40000, days=730):
    """(a) mean exit time, (b) lambda_1 from survival tail, (c) non-absorbing occupancy."""
    w = burn(walker, n)
    w = place_uniform(w)
    half = L_BOX / 2
    inside0 = np.ones(n, bool)
    alive = np.ones(n, bool)
    t_exit = np.full(n, np.nan)
    surv, occ = [], []
    for t in range(1, days + 1):
        walker.step(w)
        ins = (np.abs(w["x"]) <= half).all(axis=1)
        newly = alive & ~ins
        t_exit[newly] = t
        alive &= ins
        surv.append(alive.mean())
        occ.append(ins.mean())
    surv, occ = np.array(surv), np.array(occ)
    times = np.arange(1, days + 1, dtype=float)
    # exits on day t are detected at daily positions: mean exit time in days
    unfinished = np.isnan(t_exit).sum()
    t_mean = np.nanmean(np.where(np.isnan(t_exit), days, t_exit))
    # lambda_1: slope of ln S over the window 0.3 > S > 0.003
    m = (surv < 0.3) & (surv > 0.003)
    lam = -np.polyfit(times[m], np.log(surv[m]), 1)[0] if m.sum() >= 3 else np.nan
    te = efold(np.concatenate([[0.0], times]), np.concatenate([[1.0], occ]))
    th_i = np.flatnonzero(occ <= 0.5)
    th = times[th_i[0]] if th_i.size else np.nan
    return dict(t_mean=t_mean, unfinished=unfinished, lam=lam, efold=te, half=th, occ=occ,
                surv=surv)


def report(name, walker, check=True):
    r = box_rates(walker)
    line = (f"{name:44s} <T>={r['t_mean']:6.2f} d  k_a={DAYS_PER_YEAR/r['t_mean']:6.1f}/yr  "
            f"lam1={r['lam']:.3f}/d={r['lam']*DAYS_PER_YEAR:6.1f}/yr  lam1*<T>={r['lam']*r['t_mean']:.2f}  "
            f"F half={r['half']:.0f} d e-fold={r['efold']:.1f} d k_c={DAYS_PER_YEAR/r['efold']:6.1f}/yr")
    print(line)
    occ = r["occ"]
    occ_full = np.concatenate([[1.0], r["occ"]])
    i90 = np.trapz(occ_full[:91], dx=1.0)
    i365 = np.trapz(occ_full[:366], dx=1.0)
    i730 = np.trapz(occ_full[:731], dx=1.0)
    print(f"      integral of F: 0-90 / 0-365 / 0-730 d = {i90:.1f} / {i365:.1f} / {i730:.1f} d"
          f"  -> k_int = {DAYS_PER_YEAR/i90:.1f} / {DAYS_PER_YEAR/i365:.1f} / {DAYS_PER_YEAR/i730:.1f} per yr"
          f" (steady deficit under a sustained in-box loss); travel bouts per day = "
          f"{(1.0/walker.b[0]) if walker.mode != 'fixed' else 0.0:.3f}")
    print("      F(t) at t = 1,3,7,14,30,60,90,180,365 d: "
          + " ".join(f"{occ[t-1]:.3f}" for t in (1, 3, 7, 14, 30, 60, 90, 180, 365)))
    if check:
        cum, mx = track_stats(walker)
        nsd30 = ars30_meannsd(walker)
        dd = msd_d(walker)
        print(f"      check vs tags: 100-d cum distance median {cum:6.0f} km (tags ~1 850), "
              f"100-d max NSD median {mx:8.0f} km2 (tags ~85 000), "
              f"30-d ARS mean NSD median {nsd30:6.0f} km2 (tags ~1 600)")
        print("      D_eff = MSD/(4t) [km2/d] at t = " + ", ".join(f"{t} d: {v:.0f}" for t, v in dd.items()))
    return r


def solve_rho_for_nsd30(target=1600.0):
    lo, hi = 0.5, 0.9999
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        v = ars30_meannsd(Walker("fixed", rho=mid), n=3000)
        if v > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def part2():
    print()
    print("=" * 88)
    print("PART 2  Daily walkers from measured steps, box side 60 km, uniform stationary start")
    print("=" * 88)
    for k in (0, 1, 2):
        kk, th = STEP[k]
        print(f"state {['AR','U','D'][k]}: gamma k={kk:.2f} theta={th:.2f} km, mean {kk*th:.1f} km/d,"
              f" RMS {np.sqrt(mean_sq_step(k)):.1f} km/d, D_state=<l^2>/4 = {mean_sq_step(k)/4:.0f} km2/d")
    msd_mix = sum(PI[k] * mean_sq_step(k) for k in range(3))
    print(f"daily-step mixture without persistence: <l^2> = {msd_mix:.0f} km2, D = {msd_mix/4:.0f} km2/d;"
          f" mean daily distance {sum(PI[k]*STEP[k][0]*STEP[k][1] for k in range(3)):.1f} km/d")
    print()
    print("Continuum prediction for comparison: <T> = 0.0351 L^2/D, lambda_1 = 19.74 D/L^2")
    for dval in (25, 50, 100, 200):
        print(f"   D = {dval:3d} km2/d: <T> = {0.03514*L_BOX**2/dval:5.2f} d (k_a {DAYS_PER_YEAR*dval/(0.03514*L_BOX**2):5.0f}/yr),"
              f" lambda_1 = {19.739*dval/L_BOX**2*DAYS_PER_YEAR:5.0f}/yr")
    print()
    rho = solve_rho_for_nsd30()
    sig = np.sqrt(mean_sq_step(0) / 2.0 / (1 - rho**2))
    print(f"patch pull rho = {rho:.4f}/d chosen so that 30-d ARS mean NSD median = 1 600 km2;"
          f" stationary OU sd per coordinate = {sig:.1f} km; 95 % ellipse area = {2*np.pi*sig**2*np.log(20):.0f} km2")
    print()
    print("--- (A) free walkers (no home-range pull) ---")
    report("AR steps only, free", Walker("fixed", rho=1.0))
    for b_d in (1.0, 2.0, 3.0):
        report(f"AR+U+D free, b_U 1.5, b_D {b_d:.0f}", Walker("free", b_u=1.5, b_d=b_d))
    report("AR+U+D free, steps x18/16.5 (Argos 18 km/d)", Walker("free", b_u=1.5, b_d=2.0,
                                                                  step_scale=18.0 / 16.5))
    print()
    print("--- (B) patch-resident walkers (AR pulled to a patch centre, new patch after travel) ---")
    for b_u, b_d in ((1.0, 1.0), (1.5, 2.0), (2.0, 3.0), (3.0, 5.0)):
        report(f"patch, b_U {b_u:.1f}, b_D {b_d:.0f}", Walker("patch", b_u=b_u, b_d=b_d, rho=rho))
    print()
    print("--- (C) fixed home ranges (AR steps, fixed centre, never relocates) ---")
    for sd in (17.0, 30.0, 52.0, 80.0):
        rr = np.sqrt(1 - mean_sq_step(0) / 2.0 / sd**2)
        r = report(f"fixed range, OU sd {sd:.0f} km (rho {rr:.4f})", Walker("fixed", rho=rr),
                   check=False)
        # plateau: mean over animals in the box of P(in box | centre)
        w = burn(Walker("fixed", rho=rr), 200000, days=400)
        w = place_uniform(w)
        c = w["c"]
        p = (0.5 * (erf((L_BOX / 2 - c) / (np.sqrt(2) * sd)) - erf((-L_BOX / 2 - c) / (np.sqrt(2) * sd))))
        plateau = p.prod(axis=1).mean()
        print(f"      fixed-range plateau F(inf) = E[P(box | centre)] = {plateau:.3f}; "
              f"box / (2 pi sd^2 x 2.996) = {L_BOX**2/(2*np.pi*sd**2*np.log(20)):.3f}")


# Stalder et al. 2020 Table S1 (full text read): per-track shares of daily positions
# (AR, D, U) for the 24 tracks tagged at Skagen.
SKAGEN_AR_D_U = [
    (80.9, 3.7, 15.4), (80.6, 5.0, 14.4), (91.3, 1.3, 7.5), (69.6, 8.8, 21.7), (83.9, 1.4, 14.7),
    (81.7, 11.8, 6.5), (76.0, 5.1, 18.9), (70.6, 5.0, 24.4), (71.4, 6.1, 22.4), (78.8, 8.2, 12.9),
    (77.1, 2.1, 20.8), (53.7, 17.1, 29.3), (73.0, 9.0, 18.0), (65.5, 4.2, 30.3), (50.5, 18.4, 31.1),
    (77.4, 10.0, 12.7), (91.5, 3.3, 5.2), (76.3, 7.2, 16.5), (84.2, 2.5, 13.3), (78.1, 5.4, 16.5),
    (66.0, 11.9, 22.2), (77.5, 11.2, 11.2), (73.9, 8.5, 17.6), (77.0, 4.8, 18.1)]
# Wadden Sea tracks (Mando, Romo), the most resident animals in the table, for a resident bound.
WADDEN_AR_D_U = [(98.4, 0.8, 0.8), (97.3, 0.5, 2.3), (99.4, 0.6, 0.0), (99.5, 0.5, 0.0),
                 (98.0, 1.0, 1.0), (98.5, 0.8, 0.8)]


def hetero(rows, rho, label, b_u=1.5, b_d=2.0, n_each=6000, days=730):
    occ = np.zeros(days)
    surv = np.zeros(days)
    tm = []
    for ar, dd, uu in rows:
        uu = max(uu, 0.05)
        dd = max(dd, 0.05)
        r = box_rates(Walker("patch", b_u=b_u, b_d=b_d, rho=rho, pi=(ar, uu, dd)), n=n_each,
                      days=days)
        occ += r["occ"]
        surv += r["surv"]
        tm.append(r["t_mean"])
    occ /= len(rows)
    surv /= len(rows)
    times = np.arange(1, days + 1, dtype=float)
    te = efold(np.concatenate([[0.0], times]), np.concatenate([[1.0], occ]))
    of = np.concatenate([[1.0], occ])
    ints = [np.trapz(of[:t + 1], dx=1.0) for t in (90, 365, 730)]
    t_mean = float(np.mean(tm))
    m = (surv < 0.3) & (surv > 0.003)
    lam = -np.polyfit(times[m], np.log(surv[m]), 1)[0]
    print(f"{label}: animals {len(rows)}, mean AR share {np.mean([r[0] for r in rows]):.1f} %")
    print(f"      <T> = {t_mean:.2f} d (k_a {DAYS_PER_YEAR/t_mean:.0f}/yr), lambda_1 (pooled survival)"
          f" = {lam*DAYS_PER_YEAR:.0f}/yr, F e-fold = {te:.1f} d (k_c {DAYS_PER_YEAR/te:.0f}/yr)")
    print(f"      integral of F 0-90 / 0-365 / 0-730 d = {ints[0]:.1f} / {ints[1]:.1f} / {ints[2]:.1f} d"
          f" -> k_int = {DAYS_PER_YEAR/ints[0]:.0f} / {DAYS_PER_YEAR/ints[1]:.0f} / {DAYS_PER_YEAR/ints[2]:.0f} /yr")
    print("      F(t) at t = 1,3,7,14,30,60,90,180,365,730 d: "
          + " ".join(f"{occ[t-1]:.3f}" for t in (1, 3, 7, 14, 30, 60, 90, 180, 365, 730)))


def part3():
    print()
    print("=" * 88)
    print("PART 3  Heterogeneous animals: per-track mode shares (Stalder Table S1), patch walker")
    print("=" * 88)
    rho = solve_rho_for_nsd30()
    print(f"rho = {rho:.4f}")
    hetero(SKAGEN_AR_D_U, rho, "Skagen-tagged tracks, b_U 1.5, b_D 2")
    hetero(SKAGEN_AR_D_U, rho, "Skagen-tagged tracks, b_U 3, b_D 5", b_u=3.0, b_d=5.0)
    hetero(WADDEN_AR_D_U, rho, "Wadden Sea residents (bound), b_U 1.5, b_D 2")
    # a resident patch (rho from the fixed 17 km range) for the most resident tracks
    rho17 = np.sqrt(1 - mean_sq_step(0) / 2.0 / 17.0**2)
    hetero(WADDEN_AR_D_U, rho17, "Wadden Sea residents, tighter patch (sd 17 km)")


if __name__ == "__main__":
    import sys
    if "--part3" in sys.argv:
        part3()
    else:
        part1()
        part2()
        part3()

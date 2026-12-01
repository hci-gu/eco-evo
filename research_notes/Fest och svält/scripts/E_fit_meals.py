"""Fit pulsed-meal (feast/famine) and continuous-feeding models to stomach-content distributions.

Run: python3 -I scripts/E_fit_meals.py data/fish.csv data/sim_table.npz [CAP_PCT S_DET_PCT REGURG BOOT]
     > tables/E_fit_meals_*.txt
  CAP_PCT  stomach capacity, % BW (default 10) [J: satiation meals 5-8 % BW + older content]
  S_DET    detection limit, % BW (default 0.03): contents below it count as empty in the data
  REGURG   0 (drop regurgitated fish, default) or 1 (add them as fed, content unknown = censored)
  BOOT     haul bootstrap replicates (default 200)

Observable per fish: x = sqrt(S / S_cap) = (time to evacuate the content) / (time to evacuate a full
stomach, t_cap). Under the square-root model x is free of size, temperature and evacuation constants;
those enter only through t_cap = 2 sqrt(S_cap) / R' (hours), which converts the dimensionless meal rate
lam' (meals per t_cap) to meals per day: lambda = lam' x 24 / t_cap.
Bins: [0, x_det) = empty or trace (coded empties included), 12 log bins to x = 0.9, [0.9, inf).
Fed fish with unweighed prey: censored, P(x >= x_det).
Models (binned multinomial likelihood):
  PULSED   gamma-renewal arrivals (rate lam', shape alpha), lognormal meal size, room-limited, pooled
           stomach (C_sim_table.py); grid search; 4 parameters.
  POISSON  alpha = 1 (3 par.).   INDEP  Poisson, meals evacuated independently (3 par.).
  DAILY    near-periodic (alpha 50) at one meal per 24 h (lam' = median t_cap / 24 h; 2 par.):
           a fixed daily feeding window with overnight evacuation, no famine.
  CONT     continuous feeding at a constant rate per fish, rates lognormal over fish: x lognormal (2 par.).
  CONT0    CONT + a share p0 of fish not feeding at all (zero-inflated; 3 par.).
  PULSED+H the PULSED law with the meal rate gamma-distributed over hauls (CV c): haul clustering.
Derived (PULSED best): lambda (meals/d), mean gap, meal size eaten (% BW), P(gap > emptying time),
intake / lab Cmax, and the gap split (see main()).
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import logsumexp, gammaln
sys.path.insert(0, os.path.dirname(__file__))
from common import r_prime, cmax_pct, cmax_jobling_pct, GER  # noqa: E402

FLOOR = 1e-6


def load_table(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def edges_for(x_det):
    inner = np.exp(np.linspace(np.log(x_det), np.log(0.9), 13))
    return np.concatenate([[0.0], inner, [np.inf]])  # bins: [0,xdet), 12 log bins, [0.9, inf)


def cdf_from_q(P0, Q, xs):
    """P(x < xs) for each grid point; Q [..., NQ] quantiles of x | x > 0."""
    nq = Q.shape[-1]
    lev = (np.arange(nq) + 0.5) / nq
    flatQ = Q.reshape(-1, nq)
    out = np.empty((flatQ.shape[0], len(xs)))
    for i in range(flatQ.shape[0]):
        q = flatQ[i]
        if not np.isfinite(q).all():
            out[i] = 0.0
            continue
        out[i] = np.interp(xs, q, lev, left=0.0, right=1.0)
    out = out.reshape(Q.shape[:-1] + (len(xs),))
    return P0[..., None] + (1 - P0[..., None]) * out


def bin_probs(P0, Q, edges):
    fin = edges[1:-1]
    c = cdf_from_q(P0, Q, fin)
    lo = np.concatenate([np.zeros(c.shape[:-1] + (1,)), c], -1)
    hi = np.concatenate([c, np.ones(c.shape[:-1] + (1,))], -1)
    p = np.clip(hi - lo, FLOOR, None)
    cens = np.clip(1 - c[..., 0], FLOOR, None)  # P(x >= x_det)
    return np.concatenate([p, cens[..., None]], -1)  # last column: censored-fed category


def counts(df, edges):
    nb = len(edges) - 1
    c = np.zeros(nb + 1)
    w = df[df.cat == "w"]
    b = np.clip(np.searchsorted(edges, w.x.values, side="right") - 1, 0, nb - 1)
    np.add.at(c, b, 1)
    c[0] += (df.cat == "e").sum()
    c[nb] += (df.cat == "u").sum()
    return c


def haul_counts(df, edges, hauls):
    nb = len(edges) - 1
    idx = {h: i for i, h in enumerate(hauls)}
    C = np.zeros((len(hauls), nb + 1))
    w = df[df.cat == "w"]
    b = np.clip(np.searchsorted(edges, w.x.values, side="right") - 1, 0, nb - 1)
    np.add.at(C, ([idx[h] for h in w.tblHaulID], b), 1)
    e = df[df.cat == "e"]; np.add.at(C, ([idx[h] for h in e.tblHaulID], 0), 1)
    u = df[df.cat == "u"]; np.add.at(C, ([idx[h] for h in u.tblHaulID], nb), 1)
    return C


def ln_probs(mu, sd, p0, edges):
    fin = edges[1:-1]
    c = stats.norm.cdf((np.log(fin) - mu) / sd)
    c = p0 + (1 - p0) * c
    lo = np.concatenate([[0.0], c]); hi = np.concatenate([c, [1.0]])
    p = np.clip(hi - lo, FLOOR, None)
    return np.concatenate([p, [max(1 - c[0], FLOOR)]])


def fit_ln(cnt, edges, zero_infl):
    def nll(th):
        p0 = 1 / (1 + np.exp(-th[2])) if zero_infl else 0.0
        return -(cnt * np.log(ln_probs(th[0], np.exp(th[1]), p0, edges))).sum()
    best = None
    for m0 in (-2.0, -1.0, 0.0):
        for s0 in (-0.5, 0.5):
            th0 = [m0, s0, -1.0] if zero_infl else [m0, s0]
            r = optimize.minimize(nll, th0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
            if best is None or r.fun < best.fun:
                best = r
    return best


def adj(cnt):
    """Observed counts with censored fed fish spread over the fed bins in proportion (for display / G)."""
    c = cnt[:-1].astype(float).copy()
    fw = c[1:].sum()
    if fw > 0:
        c[1:] *= (fw + cnt[-1]) / fw
    return c


def gtest(cnt, p, k):
    cnt = adj(cnt); p = p[:-1]
    n = cnt.sum(); e = n * p / p.sum()
    m = cnt > 0
    G = 2 * (cnt[m] * np.log(cnt[m] / e[m])).sum()
    df = max((cnt > 0).sum() - 1 - k, 1)
    return G, df, stats.chi2.sf(G, df)


PIS = np.linspace(0.0, 0.95, 96)


def fit_two_state(LP, cnt):
    """PULSED2: a share pi of fish in a fasting state long enough to be empty (slow switching), the rest
    feed by the PULSED process. Returns (logL grid [pi, lam, mu, sig, alpha])."""
    P0b = np.exp(LP[..., 0])
    rest = (LP[..., 1:] * cnt[1:]).sum(-1)
    nfed = cnt[1:].sum()
    out = np.empty((len(PIS),) + P0b.shape)
    for i, pi in enumerate(PIS):
        out[i] = cnt[0] * np.log(pi + (1 - pi) * P0b) + nfed * np.log(1 - pi) + rest
    return out


def nowait_intake(mu, sig, theta, rng, n=20000):
    """Intake (S_cap per t_cap) when each meal (fitted size law) is eaten as soon as x^2 <= theta
    (theta 0: refeed at empty; 0.4: refeed at 40 % fill, Rindorf 2002 whiting)."""
    y = np.minimum(np.exp(np.log(mu) + sig * rng.standard_normal(n)), 1.0)
    x2 = theta
    eaten = 0.0; time = 0.0
    for yi in y:
        new = min(1.0, x2 + yi * yi)
        eaten += new - x2
        time += np.sqrt(new) - np.sqrt(theta)
        x2 = theta
    return eaten / time


def main(fish, table, cap=10.0, s_det=0.03, regurg=0, nboot=200):
    rng = np.random.default_rng(7)
    T = load_table(table)
    LAM, MU, SIG, AL = T["LAM"], T["MU"], T["SIG"], T["ALPHA"]
    x_det = np.sqrt(s_det / cap)
    edges = edges_for(x_det)
    nb = len(edges) - 1
    LP = np.log(bin_probs(T["P0"], T["Q"], edges))          # [lam, mu, sig, alpha, nb+1]
    LPi = np.log(bin_probs(T["P0i"], T["Qi"], edges))       # [lam, mu, sig, nb+1]
    with np.errstate(invalid="ignore", divide="ignore"):
        per_meal = T["INT"] / LAM[:, None, None, None]
        p_gap = T["EMPT"] / T["MEALS"]
    f = pd.read_csv(fish)
    f = f[f.empties_coded].copy()
    if not regurg:
        f = f[~f.regurg]
    f["reg"] = np.where(f.region == "Baltic", "Baltic", "NS+Sk+Kat")
    f["x"] = np.sqrt(f.pct_bw.clip(lower=0) / cap)
    f["cat"] = np.where(f.status.isin(["fed_u", "regurg"]), "u",
                        np.where(f.status.isin(["empty", "empty0"]) | (f.pct_bw < s_det), "e", "w"))
    f["Rp"] = [r_prime(s, L, t) for s, L, t in zip(f.species, f.L_cm, f["T"])]
    f["tcap"] = 2 * np.sqrt(cap / 100 * f.W) / f.Rp  # hours to evacuate a full stomach
    strata = [("cod", "NS+Sk+Kat", 1, None), ("cod", "NS+Sk+Kat", 4, None), ("cod", "NS+Sk+Kat", 3, None),
              ("cod", "NS+Sk+Kat", 1, "<30"), ("cod", "NS+Sk+Kat", 1, "30-49"), ("cod", "NS+Sk+Kat", 1, ">=50"),
              ("whiting", "NS+Sk+Kat", 1, None), ("whiting", "NS+Sk+Kat", 3, None),
              ("haddock", "NS+Sk+Kat", 1, None), ("plaice", "NS+Sk+Kat", 1, None), ("plaice", "NS+Sk+Kat", 3, None),
              ("mackerel", "NS+Sk+Kat", 2, None),
              ("cod", "Baltic", 1, None), ("cod", "Baltic", 2, None), ("cod", "Baltic", 3, None),
              ("cod", "Baltic", 4, None)]
    print(f"cap {cap} % BW, detection {s_det} % BW (x_det {x_det:.3f}), regurgitated {'added as fed' if regurg else 'dropped'}")
    print("bin edges x:", np.round(edges, 3).tolist())
    summary = []
    for sp, reg, q, size in strata:
        d = f[(f.species == sp) & (f.reg == reg) & (f.quarter == q)]
        if size is not None:
            Ls = d.L_cm
            m = {"<30": Ls < 30, "30-49": (Ls >= 30) & (Ls < 50), ">=50": Ls >= 50}[size]
            d = d[m]
        if len(d) < 60:
            continue
        name = f"{sp} {reg} Q{q}" + (f" L{size}" if size else "")
        cnt = counts(d, edges)
        N = cnt.sum()
        ll = (LP * cnt).sum(-1)                       # [lam, mu, sig, alpha]
        ib = np.unravel_index(np.nanargmax(ll), ll.shape)
        ll1 = ll[:, :, :, 1]; ib1 = np.unravel_index(np.nanargmax(ll1), ll1.shape)
        lli = (LPi * cnt).sum(-1); ibi = np.unravel_index(np.nanargmax(lli), lli.shape)
        lam_day_dimless = np.median(d.tcap) / 24.0
        iday = int(np.argmin(np.abs(np.log(LAM / lam_day_dimless))))
        lld = ll[iday, :, :, -1]; ibd = np.unravel_index(np.nanargmax(lld), lld.shape)
        rc = fit_ln(cnt, edges, False); rz = fit_ln(cnt, edges, True)
        models = {
            "PULSED": (ll[ib], 4, np.exp(LP[ib])),
            "POISSON": (ll1[ib1], 3, np.exp(LP[ib1 + (1,)])),
            "INDEP": (lli[ibi], 3, np.exp(LPi[ibi])),
            "DAILY": (lld[ibd], 2, np.exp(LP[(iday,) + ibd + (len(AL) - 1,)])),
            "CONT": (-rc.fun, 2, ln_probs(rc.x[0], np.exp(rc.x[1]), 0.0, edges)),
            "CONT0": (-rz.fun, 3, ln_probs(rz.x[0], np.exp(rz.x[1]), 1 / (1 + np.exp(-rz.x[2])), edges)),
        }
        ll2 = fit_two_state(LP, cnt)
        ib2 = np.unravel_index(np.nanargmax(ll2), ll2.shape)
        pi2 = PIS[ib2[0]]
        p2 = np.exp(LP[ib2[1:]]) * (1 - pi2); p2[0] += pi2
        models["PULSED2"] = (ll2[ib2], 5, p2)
        print("\n" + "=" * 110)
        print(f"{name}: n {int(N)} (empty/trace {int(cnt[0])}, weighed fed {int(cnt[1:nb].sum())}, censored fed "
              f"{int(cnt[nb])}), hauls {d.tblHaulID.nunique()}, median L {d.L_cm.median():.1f} cm, T {d['T'].mean():.1f} C, "
              f"median t_cap {np.median(d.tcap):.0f} h")
        aic0 = min(-2 * v[0] + 2 * v[1] for v in models.values())
        print(f"{'model':8s} {'logL':>10s} {'k':>2s} {'dAIC':>7s} {'G':>8s} {'df':>3s} {'p':>8s}  P(empty bin) obs {cnt[0] / N:.3f}")
        for k, (lv, npar, p) in models.items():
            G, df, pv = gtest(cnt, p, npar)
            print(f"{k:8s} {lv:10.1f} {npar:2d} {-2 * lv + 2 * npar - aic0:7.1f} {G:8.1f} {df:3d} {pv:8.2g}  {p[0]:.3f}")
        print("  obs vs expected bin shares (bins: empty/trace, 12 log bins, >= 0.9; censored fed fish spread over fed bins):")
        print("  obs    " + " ".join(f"{v:5.3f}" for v in adj(cnt) / N))
        for k in ("PULSED", "PULSED2", "POISSON", "INDEP", "DAILY", "CONT", "CONT0"):
            p = models[k][2][:-1]
            print(f"  {k:7s}" + " ".join(f"{v:5.3f}" for v in p / p.sum()))
        lam_b, mu_b, sig_b, al_b = LAM[ib[0]], MU[ib[1]], SIG[ib[2]], AL[ib[3]]
        print(f"  PULSED best: lam' {lam_b:.3f} per t_cap, meal median y {mu_b:.3f} (= {cap * mu_b ** 2:.2f} % BW), "
              f"sigma {sig_b}, alpha {al_b}; POISSON best lam' {LAM[ib1[0]]:.3f} mu {MU[ib1[1]]:.3f} sig {SIG[ib1[2]]}; "
              f"INDEP lam' {LAM[ibi[0]]:.3f} mu {MU[ibi[1]]:.3f}")
        print(f"  CONT lognormal x: median {np.exp(rc.x[0]):.3f} sd {np.exp(rc.x[1]):.2f}; CONT0 p0 "
              f"{1 / (1 + np.exp(-rz.x[2])):.3f} median {np.exp(rz.x[0]):.3f} sd {np.exp(rz.x[1]):.2f}")

        # ---------- derived quantities for a grid index ----------
        cm = cmax_pct(sp, d.W.values, d.L_cm.values, d["T"].values)
        cj = cmax_jobling_pct(d.W.values, d["T"].values) if sp == "cod" else np.full(len(d), np.nan)
        tc = d.tcap.values
        nw_cache = {}
        mean_y = {(jj, kk): np.mean(np.minimum(np.exp(np.log(MU[jj]) + SIG[kk] * np.random.default_rng(3).standard_normal(20000)), 1))
                  for jj in range(len(MU)) for kk in range(len(SIG))}

        def derived(g, pi=0.0):
            i, j, k, a = g
            lamd = LAM[i] * 24.0 / tc                         # meals per day per fish
            intake = (1 - pi) * T["INT"][g] * cap * 24.0 / tc  # % BW / d per fish
            c_empty = cap * 24.0 / tc                         # refeed at empty with full meals
            c_40 = cap * 24.0 / tc * 0.6 / (1 - np.sqrt(0.4))  # refeed at 40 % fill
            if (j, k) not in nw_cache:
                nw_cache[(j, k)] = (nowait_intake(MU[j], SIG[k], 0.0, rng, 4000),
                                    nowait_intake(MU[j], SIG[k], 0.4, rng, 4000))
            nw0, nw40 = nw_cache[(j, k)]
            out = dict(lam_d=np.median(lamd), gap_d=np.median(1 / lamd), meal_bw=cap * per_meal[g],
                       p_gap=p_gap[g], P0_true=pi + (1 - pi) * T["P0"][g], pi=pi, intake_bw=np.mean(intake),
                       I_cmax=np.nanmean(intake / cm), I_jobl=np.nanmean(intake / cj),
                       Cempty_cmax=np.nanmean(c_empty / cm), C40_cmax=np.nanmean(c_40 / cm))
            if sp != "cod":
                out["I_jobl"] = np.nan
            # Reference: refeed at empty with a full (S_cap) meal gives 1 S_cap per t_cap (= c_empty, which
            # reproduces FB4 cod Cmax at S_cap 10 % BW: see Cempty_cmax). Pooled sqrt: intake = E[2x] = INT.
            I = (1 - pi) * T["INT"][g]; P0t = pi + (1 - pi) * T["P0"][g]
            out["wait_state_log"] = np.log(1 / (1 - pi)) / np.log(1 / I) if I < 1 else np.nan
            fed = I / max(1 - P0t, 1e-9)              # intake per fed time (empty periods cut out)
            out["I_ref"] = I                           # intake / c_empty
            out["fed_ref"] = fed
            out["wait_log"] = np.log(1 / max(1 - P0t, 1e-9)) / np.log(1 / I) if I < 1 else np.nan
            out["wait_add"] = (fed - I) / (1 - I) if I < 1 else np.nan
            out["overlap"] = LAM[i] * mean_y[(j, k)]  # meals per meal-emptying time (M/G/inf mean meals present)
            out["Inw_e"] = nw0                         # fitted meals, each eaten when the stomach is empty
            out["Inw_40"] = nw40                       # ... when fill <= 40 %
            return out

        best1 = derived(ib)
        best = derived(ib2[1:], pi2)
        print(f"  PULSED2 best: pi (fasting, empty) {pi2:.2f}; feeding state lam' {LAM[ib2[1]]:.3f}, meal median "
              f"{cap * MU[ib2[2]] ** 2:.2f} % BW, sigma {SIG[ib2[3]]}, alpha {AL[ib2[4]]}")
        print("  derived (PULSED best): " + ", ".join(f"{k} {v:.3f}" for k, v in best1.items()))
        x_obs = (24 * d.Rp * np.sqrt(d.W * d.pct_bw.clip(lower=0) / 100) / d.W * 100 / cm)
        x_obs = x_obs[d.cat != "u"]
        print(f"  data: ration/lab Cmax from contents (pooled sqrt) {np.nanmean(x_obs):.3f}; model intake/Cmax "
              f"{best['I_cmax']:.3f} (Jobling {best['I_jobl']:.3f})")
        print("  derived (PULSED2 best): " + ", ".join(f"{k} {v:.3f}" for k, v in best.items()))

        # ---------- haul random effect on lam' (gamma, CV c), meal law profiled ----------
        hauls = d.tblHaulID.unique()
        C = haul_counts(d, edges, hauls)
        fine = np.exp(np.linspace(np.log(LAM[0]), np.log(LAM[-1]), 240))
        lf = np.log(fine)
        best_h = (-np.inf,)
        a = ib[3]  # arrival regularity fixed at the PULSED best; meal median profiled near its best
        for j in range(max(ib[1] - 3, 0), min(ib[1] + 4, len(MU))):
            if True:
                for k in range(len(SIG)):
                    lp = LP[:, j, k, a, :]  # [lam, bins]
                    lpf = np.stack([np.interp(lf, np.log(LAM), lp[:, b]) for b in range(lp.shape[1])], -1)
                    HL = C @ lpf.T  # [hauls, fine]
                    for cv in (0.05, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                        sh = 1 / cv ** 2
                        for lm in LAM:
                            sc = lm / sh
                            logw = (sh - 1) * lf - fine / sc - gammaln(sh) - sh * np.log(sc) + lf  # pdf x lam (log grid)
                            logw -= logsumexp(logw)
                            tot = logsumexp(HL + logw[None, :], axis=1).sum()
                            if tot > best_h[0]:
                                best_h = (tot, lm, cv, j, k, a)
        tot, lm, cv, j, k, a = best_h
        print(f"  PULSED+H: logL {tot:.1f} vs PULSED {ll[ib]:.1f} (dlogL {tot - ll[ib]:.1f}, +1 par.); mean lam' {lm:.3f}, "
              f"between-haul CV of lam' {cv}, meal median {cap * MU[j] ** 2:.2f} % BW sigma {SIG[k]}, alpha {AL[a]}")

        # ---------- haul bootstrap of the PULSED fit ----------
        hid = {h: i for i, h in enumerate(hauls)}
        bs = []
        for _ in range(nboot):
            pick = rng.integers(0, len(hauls), len(hauls))
            cb = C[pick].sum(0)
            llb = fit_two_state(LP, cb)
            gb = np.unravel_index(np.nanargmax(llb), llb.shape)
            bs.append(derived(gb[1:], PIS[gb[0]]))
        bs = pd.DataFrame(bs)
        lo, hi = bs.quantile(0.05), bs.quantile(0.95)
        print("  haul-bootstrap 90 % intervals (PULSED2): " + ", ".join(f"{c} {lo[c]:.3f}-{hi[c]:.3f}" for c in bs.columns))
        aic = {k: -2 * v[0] + 2 * v[1] for k, v in models.items()}
        summary.append(dict(stratum=name, n=int(N), hauls=len(hauls), P0_obs=cnt[0] / N,
                            best_model=min(aic, key=aic.get),
                            dAIC_CONT0=aic["CONT0"] - aic["PULSED2"], dAIC_DAILY=aic["DAILY"] - aic["PULSED2"],
                            G_df_P2=gtest(cnt, models["PULSED2"][2], 5)[0] / gtest(cnt, models["PULSED2"][2], 5)[1],
                            G_df_C0=gtest(cnt, models["CONT0"][2], 3)[0] / gtest(cnt, models["CONT0"][2], 3)[1],
                            pi=pi2, lam_tcap=LAM[ib2[1]], alpha=AL[ib2[4]], pi_lo=lo["pi"], pi_hi=hi["pi"],
                            dAIC_P1=aic["PULSED"] - aic["PULSED2"], lam_d=best["lam_d"],
                            lam_d_lo=lo["lam_d"], lam_d_hi=hi["lam_d"], gap_d=best["gap_d"], meal_bw=best["meal_bw"],
                            meal_lo=lo["meal_bw"], meal_hi=hi["meal_bw"], p_gap=best["p_gap"],
                            I_cmax=best["I_cmax"], I_lo=lo["I_cmax"], I_hi=hi["I_cmax"],
                            Cempty_cmax=best["Cempty_cmax"], I_ref=best["I_ref"], P0_true=best["P0_true"],
                            overlap=best["overlap"], wait_state=best["wait_state_log"], wait_log=best["wait_log"], wl_lo=lo["wait_log"], wl_hi=hi["wait_log"],
                            wait_add=best["wait_add"], Inw_e=best["Inw_e"], Inw_40=best["Inw_40"], cv_haul=cv))
    s = pd.DataFrame(summary)
    pd.set_option("display.width", 300)
    print("\n\nSUMMARY")
    print(s.round(3).to_string(index=False))
    return s


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], *(float(v) for v in a[3:5]), *(int(v) for v in a[5:7]))

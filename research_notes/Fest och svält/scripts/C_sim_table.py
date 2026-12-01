"""Stationary stomach-content distributions of a pulsed-meal process (dimensionless table).

Run: python3 -I scripts/C_sim_table.py data/sim_table.npz

Model (pooled square-root stomach, ICES WGSAM generic model):
  dS/dt = -R' sqrt(S). With x = sqrt(S / S_cap) (S_cap = capacity = satiation fill, % BW) and
  time in units of t_cap = 2 sqrt(S_cap) / R' (time to empty a full stomach), x falls at rate 1.
  A meal of size m (y = sqrt(m / S_cap), y <= 1) sets x <- min(1, sqrt(x^2 + y^2)) (room-limited).
  So the content distribution in x depends only on the dimensionless arrival rate
  lam = lambda * t_cap (meals per full-stomach emptying time), the meal-size law and the arrival
  regularity - not on fish size, temperature or the evacuation constants.
Arrivals: gamma renewal, rate lam, shape alpha (1 = Poisson; 50 = near-periodic, a fixed daily
  window when lam = t_cap / 24 h). Meal size: y lognormal (median mu, log-sd sigma), y > 1 -> 1.
Output per grid point: P(x == 0) (stomach empty), 400 quantiles of x given x > 0, intake rate
  (S_cap units per t_cap) over the second half of the run, meal count and the share of meals followed by
  an empty stomach before the next meal (P(gap > emptying time)).
Independent-meal variant (each meal evacuated on its own, x^2 = sum (y_j - a_j)_+^2; Poisson only)
  stored separately as a sensitivity.
"""
import sys
import numpy as np

LAM = np.exp(np.linspace(np.log(0.01), np.log(30.0), 36))
MU = np.exp(np.linspace(np.log(0.05), np.log(1.0), 12))
SIG = np.array([0.25, 0.5, 0.8, 1.2])
ALPHA = np.array([0.5, 1.0, 2.0, 8.0, 50.0])
NQ = 400
N = 8000


def sim_pooled(lam, mu, sig, alpha, rng):
    t_end = max(60.0 / lam, 8.0)
    x = np.zeros(N)
    t = np.zeros(N)
    # first arrival from the equilibrium delay of the renewal process (length-biased interval x U)
    first = rng.gamma(alpha + 1.0, 1.0 / (alpha * lam), N) * rng.random(N)
    tnext = first
    T_obs = t_end + rng.random(N) / lam  # random observation phase
    eaten = np.zeros(N)
    meals = np.zeros(N)
    emptied = np.zeros(N)
    half = T_obs / 2
    active = np.ones(N, bool)
    while active.any():
        a = active & (tnext < T_obs)
        if not a.any():
            break
        dt = tnext[a] - t[a]
        x_before = x[a] - dt
        went_empty = x_before <= 0
        x_before = np.maximum(x_before, 0.0)
        y = np.minimum(np.exp(np.log(mu) + sig * rng.standard_normal(a.sum())), 1.0)
        x_after = np.minimum(1.0, np.sqrt(x_before ** 2 + y ** 2))
        in_window = tnext[a] >= half[a]
        eaten[a] += np.where(in_window, x_after ** 2 - x_before ** 2, 0.0)
        meals[a] += in_window
        emptied[a] += in_window & went_empty  # previous content emptied before this meal
        x[a] = x_after
        t[a] = tnext[a]
        tnext[a] = tnext[a] + rng.gamma(alpha, 1.0 / (alpha * lam), a.sum())
        active = tnext < T_obs
    xo = np.maximum(x - (T_obs - t), 0.0)
    intake = eaten.sum() / (T_obs - half).sum()
    return xo, intake, meals.sum(), emptied.sum()


def sim_independent(lam, mu, sig, rng):
    # Poisson shot noise: past meals in a window of 1 (cap emptying time >= any meal's)
    k = rng.poisson(lam * 1.0, N)
    tot = k.sum()
    age = rng.random(tot)
    y = np.minimum(np.exp(np.log(mu) + sig * rng.standard_normal(tot)), 1.0)
    rem = np.maximum(y - age, 0.0) ** 2
    idx = np.repeat(np.arange(N), k)
    x2 = np.bincount(idx, weights=rem, minlength=N)
    return np.sqrt(np.minimum(x2, 1.0))


def qsum(xo):
    p0 = float((xo <= 0).mean())
    pos = xo[xo > 0]
    q = np.quantile(pos, (np.arange(NQ) + 0.5) / NQ) if len(pos) >= 20 else np.full(NQ, np.nan)
    return p0, q


def main(out):
    rng = np.random.default_rng(20261201)
    shape = (len(LAM), len(MU), len(SIG), len(ALPHA))
    P0 = np.zeros(shape); Q = np.zeros(shape + (NQ,), np.float32)
    INT = np.zeros(shape); MEALS = np.zeros(shape); EMPT = np.zeros(shape)
    shp_i = shape[:3]
    P0i = np.zeros(shp_i); Qi = np.zeros(shp_i + (NQ,), np.float32)
    for i, lam in enumerate(LAM):
        for j, mu in enumerate(MU):
            for k, sig in enumerate(SIG):
                for a, al in enumerate(ALPHA):
                    xo, intake, m, e = sim_pooled(lam, mu, sig, al, rng)
                    P0[i, j, k, a], Q[i, j, k, a] = qsum(xo)
                    INT[i, j, k, a] = intake; MEALS[i, j, k, a] = m; EMPT[i, j, k, a] = e
                xo = sim_independent(lam, mu, sig, rng)
                P0i[i, j, k], Qi[i, j, k] = qsum(xo)
        print(f"lam {lam:.3f} done; P0 at mu {MU[6]:.2f} sig 0.5 alpha 1: {P0[i, 6, 1, 1]:.3f}", flush=True)
    # analytic check, Poisson, low lam: P0 ~ exp(-lam E[min(y,1)]) for independent meals
    ey = lambda mu, s: np.mean(np.minimum(np.exp(np.log(mu) + s * np.random.default_rng(1).standard_normal(200000)), 1))
    for i in [i for i in (0, 8, 16) if i < len(LAM)]:
        print(f"check lam {LAM[i]:.3f} mu {MU[6]:.2f}: independent P0 {P0i[i, 6, 1]:.4f} vs exp(-lam E[y]) "
              f"{np.exp(-LAM[i] * ey(MU[6], 0.5)):.4f}; pooled P0 {P0[i, 6, 1, 1]:.4f}")
    np.savez_compressed(out, LAM=LAM, MU=MU, SIG=SIG, ALPHA=ALPHA, P0=P0, Q=Q, INT=INT, MEALS=MEALS, EMPT=EMPT,
                        P0i=P0i, Qi=Qi)


if __name__ == "__main__":
    main(sys.argv[1])

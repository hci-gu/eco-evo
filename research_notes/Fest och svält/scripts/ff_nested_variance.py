"""Within- vs between-'haul' variance of the stomach-based rate x when the famine is
REGIONAL (shared by all fish in a region for days-weeks) on top of individual Poisson
meals. A haul samples fish of one region in one state, so the share of var(x) explained
by the region state is an upper bound on the between-haul share. Field (ICES, "Cmax för
vild fisk" C_variance_components): fish within haul 0.79-0.83, haul 0.12-0.17, quarter
0.01-0.06. Same stomach as ff_stomach_sim.py (S0, phi; lipostat deficit appetite).

Two levels: region ON/OFF (exp. means TR, TG); inside ON, meals of mean size m
(Cmax-days) at mean gap g_in; plus, optionally, a background of small Poisson
meals everywhere (m_b every g_b) so that OFF is not total famine.
"""
import numpy as np


def run(TR, TG, m, g_in, m_b=0.0, g_b=1.0, S0=1.47, phi=2.02, n=3000, days=400.0,
        burn=80.0, dt=0.02, seed=3):
    rng = np.random.default_rng(seed)
    r = 1.0 / np.sqrt(S0)
    G = phi ** 2 * S0
    S = np.full(n, S0)
    D = np.zeros(n)
    if TG > 0:
        region = rng.random(n) < TR / (TR + TG)
    else:
        region = np.ones(n, bool)
    meal = np.zeros(n, bool)
    bmeal = np.zeros(n, bool)
    T_on = 0.02
    xs, rs = [], []
    sum_x = 0.0
    cnt = 0
    empty = 0
    for k in range(int(days / dt)):
        if TG > 0:
            u = rng.random(n)
            region = np.where(region, u >= dt / TR, u < dt / TG)
        u = rng.random(n)
        meal = np.where(meal, u >= dt / T_on, u < dt / g_in) & region
        if m_b > 0:
            u = rng.random(n)
            bmeal = np.where(bmeal, u >= dt / T_on, u < dt / g_b)
        target = np.minimum(G, S0 + D)
        room = np.maximum(target - S, 0.0)
        rate = np.where(meal, m / T_on, 0.0) + np.where(bmeal, m_b / T_on, 0.0)
        eat = np.minimum(rate * dt, room)
        S = S + eat
        x = r * np.sqrt(S)
        dS = np.minimum(x * dt, S)
        S = S - dS
        D = np.clip(D + dt - dS, 0.0, 2 * G)
        if k * dt >= burn:
            sum_x += (dS / dt).sum()
            cnt += n
            empty += int((S < 0.01).sum())
            if k % 50 == 0:
                xs.append(r * np.sqrt(S))
                rs.append(region.copy())
    xs = np.concatenate(xs)
    rs = np.concatenate(rs)
    tot = xs.var()
    between = 0.0
    for st in (True, False):
        sel = rs == st
        if sel.any():
            between += sel.mean() * (xs[sel].mean() - xs.mean()) ** 2
    return dict(mean=sum_x / cnt, empty=empty / cnt, cv=xs.std() / xs.mean(),
                p95=np.quantile(xs, 0.95), pgt1=(xs > 1).mean(), between=between / tot)


def main():
    print("Within/between split, stomach of cod 47 cm (S0 1.47, phi 2.02); field targets")
    print("  cod vs Jobling: mean 0.36 empty 0.165 cv 0.87 p95 0.94 P(x>1) 0.045, between-haul share 0.12-0.17")
    print("  whiting (S0 1.58, phi 1.60) vs ARV: mean 0.20 empty 0.46 cv 1.47 p95 0.82 P(x>1) 0.026")
    cases = [
        ("no regions, meals m 1 every 2.8 d", (1.0, 0.0, 1.0, 2.8)),
        ("no regions, meals m 2 every 5.5 d", (1.0, 0.0, 2.0, 5.5)),
        ("no regions, meals m 0.5 every 1.4 d", (1.0, 0.0, 0.5, 1.4)),
        ("regions 7/7 d, inside m 1 every 1.4 d", (7.0, 7.0, 1.0, 1.4)),
        ("regions 14/28 d, inside m 1 every 0.9 d", (14.0, 28.0, 1.0, 0.9)),
        ("regions 30/30 d, inside m 1 every 1.4 d", (30.0, 30.0, 1.0, 1.4)),
        ("regions 14/28 d, inside m 4 every 3.5 d", (14.0, 28.0, 4.0, 3.5)),
    ]
    for sp, par in (("cod47", dict(S0=1.47, phi=2.02)), ("whiting30", dict(S0=1.58, phi=1.60))):
        print("#", sp)
        for name, (TR, TG, m, g) in cases:
            o = run(TR, TG, m, g, **par)
            print(f"  {name:42s} mean {o['mean']:.2f} empty {o['empty']:.2f} cv {o['cv']:.2f} "
                  f"p95 {o['p95']:.2f} P(x>1) {o['pgt1']:.3f} between-state share {o['between']:.2f}")
        for name, (TR, TG, m, g) in (("whiting: no regions, m 1 every 5 d", (1.0, 0.0, 1.0, 5.0)),
                                      ("whiting: no regions, m 0.5 every 2.5 d", (1.0, 0.0, 0.5, 2.5)),
                                      ("whiting: no regions, m 0.25 every 1.25 d", (1.0, 0.0, 0.25, 1.25))):
            if sp == "whiting30":
                o = run(TR, TG, m, g, **par)
                print(f"  {name:42s} mean {o['mean']:.2f} empty {o['empty']:.2f} cv {o['cv']:.2f} "
                      f"p95 {o['p95']:.2f} P(x>1) {o['pgt1']:.3f} between-state share {o['between']:.2f}")


if __name__ == "__main__":
    main()

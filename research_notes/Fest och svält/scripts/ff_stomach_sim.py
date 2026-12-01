"""Feast and famine with a finite stomach: what mean intake / Cmax does a given
pulse structure of food give, and which pulse structures reproduce the field
stomach snapshots (ICES cod / whiting, "Cmax for vild fisk" tables)?

Units: time in days, stomach content S in Cmax-days (1 = one day of the lab
sustained maximum consumption Cmax). Research note only; nothing in the model
code or library is read or changed.

Stomach (square-root gastric evacuation, Andersen 2001 / WGSAM):
    processing x = r sqrt(S)   (Cmax/day), dS/dt = intake - x
    S0   = fill that sustains x = 1 (Cmax-days; s0_derivation.py: cod 47 cm 1.47,
           whiting 30 cm 1.58 at 7 C; 1.1-1.7 over 25-65 cm and 7-10 C)
    phi  = x at the gorged content G (Andersen et al. 2021, vs Jobling / ARV Cmax:
           cod 47 cm 2.02, whiting 30 cm 1.60)
    r    = 1 / sqrt(S0);  G = phi^2 S0 (cod 6.0, whiting 4.0 Cmax-days).
Appetite (lipostat, keeps the long-run ad-lib intake at Cmax = 1):
    deficit D, dD/dt = 1 - x, D in [0, D_cap]; target fill = min(G, S0 + D);
    a fish with food in front of it eats at up to E_on until S = target.
    Ad lib (food always there): S -> S0, x -> 1 (the lab Cmax).
    After a fast the target rises to G (gorging, x up to phi).
Food (telegraph process per fish): ON spells (exponential, mean T_on) in
which the fish can ingest at rate E_on (Cmax/day), OFF spells (mean T_off)
with nothing. T_on -> 0 with E_on T_on = m gives Poisson meals of mean size m.
Mean availability A = E_on T_on / (T_on + T_off) (what an unlimited gut eats).

Output per scenario: realised mean intake / Cmax (= mean x), share of time
with an empty stomach (S < 0.01), and the snapshot distribution of x across
fish (mean, CV, P95, P(x > 1)) - the same statistics the ICES table gives.
"""
import argparse
import numpy as np


def simulate(T_on, T_off, E_on, S0=1.47, phi=2.02, D_cap=None, n=2000, days=250.0,
             burn=50.0, dt=0.02, seed=1):
    rng = np.random.default_rng(seed)
    r = 1.0 / np.sqrt(S0)
    G = phi ** 2 * S0
    if D_cap is None:
        D_cap = 2.0 * G
    S = np.full(n, S0)
    D = np.zeros(n)
    duty = T_on / (T_on + T_off) if T_off > 0 else 1.0
    on = rng.random(n) < duty
    steps = int(days / dt)
    nburn = int(burn / dt)
    sum_x = 0.0
    cnt = 0
    empty = 0
    snaps = []
    p_off = dt / T_on if T_on > 0 else 1.0
    p_on = dt / T_off if T_off > 0 else 1.0
    snap_every = int(1.0 / dt)
    for k in range(steps):
        # switch food state
        u = rng.random(n)
        if T_off > 0:
            on = np.where(on, u >= p_off, u < p_on)
        else:
            on[:] = True
        # eat
        target = np.minimum(G, S0 + D)
        room = np.maximum(target - S, 0.0)
        eat = np.where(on, np.minimum(E_on * dt, room), 0.0)
        S = S + eat
        # process
        x = r * np.sqrt(S)
        dS = np.minimum(x * dt, S)
        S = S - dS
        D = np.clip(D + dt - dS, 0.0, D_cap)
        if k >= nburn:
            xr = dS / dt
            sum_x += xr.sum()
            cnt += n
            empty += int((S < 0.01).sum())
            if (k - nburn) % snap_every == 0:
                snaps.append(r * np.sqrt(S))
    xs = np.concatenate(snaps)
    mean = sum_x / cnt
    out = dict(T_on=T_on, T_off=T_off, E_on=E_on, avail=E_on * duty, G=G, phi=phi, S0=S0,
               mean=mean, empty=empty / cnt, snap_mean=xs.mean(),
               cv=xs.std() / max(xs.mean(), 1e-9), p95=np.quantile(xs, 0.95),
               p_gt1=(xs > 1.0).mean())
    return out


def fmt(o):
    return (f"T_on {o['T_on']:6.3f} T_off {o['T_off']:6.2f} E_on {o['E_on']:7.1f} "
            f"avail {o['avail']:6.2f} | mean {o['mean']:.2f} empty {o['empty']:.2f} "
            f"cv {o['cv']:.2f} p95 {o['p95']:.2f} P(x>1) {o['p_gt1']:.2f}")


SPECIES = {"cod47": dict(S0=1.47, phi=2.02), "whiting30": dict(S0=1.58, phi=1.60)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    a = ap.parse_args()
    blk = a.block

    print("Targets, single stomachs NS+Sk+Kat (Cmax för vild fisk tables; x = evacuation / lab Cmax):")
    print("  cod vs Jobling 1988:  mean 0.36, empty 0.165, cv 0.87, p95 0.94, P(x>1) 0.045")
    print("  whiting vs ARV 2003:  mean 0.20, empty 0.46,  cv 1.47, p95 0.82, P(x>1) 0.026")
    print()
    for sp, par in SPECIES.items():
        print("#" * 30, sp, par, "G = %.2f Cmax-d" % (par["phi"] ** 2 * par["S0"]))
        if blk in (0, 1):
            print("1. Mean-field cell (the model): food always there, ingestion up to X Cmax/day")
            for X in (0.36, 1.0, 3.0, 30.0):
                print("  ", fmt(simulate(1.0, 0.0, X, **par)))
        if blk in (0, 2):
            print("2. Poisson meals (no clumping beyond Poisson): contact 0.02 d, meal ~ m Cmax-d, mean gap T_off")
            for m in (0.25, 0.5, 1.0, 2.0, 4.0):
                for T_off in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
                    if m / T_off > 2.5 or m / T_off < 0.08:
                        continue
                    print("   m %4.2f" % m, fmt(simulate(0.02, T_off, m / 0.02, **par)))
        if blk in (0, 3):
            print("3. Feast and famine: food-rich spells (ingestion up to 30 Cmax/day, the model's X)")
            print("   of mean T_on, separated by empty spells of mean T_off")
            for T_on in (0.25, 1.0, 3.0):
                for T_off in (1.0, 2.0, 4.0, 7.0, 14.0, 30.0):
                    print("  ", fmt(simulate(T_on, T_off, 30.0, **par)))
        if blk in (0, 4):
            print("4. Regional famine over local Poisson meals (meal m 1 Cmax-d every 1 d inside a region)")
            for (TR, TG) in ((3.0, 3.0), (7.0, 7.0), (14.0, 14.0), (14.0, 42.0), (30.0, 30.0)):
                print("   region on %4.0f d off %4.0f d:" % (TR, TG), fmt(nested(TR, TG, 1.0, 1.0, **par)))
        print()
    if blk in (0, 5):
        print("5. Sensitivity of block 3 (T_on 0.25 d) to S0 1.1 / 1.7, phi 1.45 / 2.7, D_cap S0 / 10 G")
        for T_off in (2.0, 4.0, 7.0, 14.0):
            for S0, phi, dc in ((1.1, 2.02, None), (1.7, 2.02, None), (1.47, 1.45, None),
                                (1.47, 2.7, None), (1.47, 2.02, 1.47), (1.47, 2.02, 60.0)):
                o = simulate(0.25, T_off, 30.0, S0=S0, phi=phi, D_cap=dc)
                print("   S0 %.2f phi %.2f Dcap %s" % (S0, phi, "2G" if dc is None else "%.1f" % dc), fmt(o))


def nested(T_region_on, T_region_off, m, gap_in, S0=1.47, phi=2.02, n=2000, days=400.0,
           burn=80.0, dt=0.02, seed=2):
    """Poisson meals (size ~m, mean gap gap_in) only while inside a prey region."""
    rng = np.random.default_rng(seed)
    r = 1.0 / np.sqrt(S0)
    G = phi ** 2 * S0
    D_cap = 2.0 * G
    S = np.full(n, S0)
    D = np.zeros(n)
    region = rng.random(n) < T_region_on / (T_region_on + T_region_off)
    meal = np.zeros(n, bool)
    T_on = 0.02
    E_on = m / T_on
    steps = int(days / dt)
    nburn = int(burn / dt)
    sum_x = 0.0
    cnt = 0
    empty = 0
    snaps = []
    for k in range(steps):
        u = rng.random(n)
        region = np.where(region, u >= dt / T_region_on, u < dt / T_region_off)
        u = rng.random(n)
        meal = np.where(meal, u >= dt / T_on, u < dt / gap_in) & region
        target = np.minimum(G, S0 + D)
        room = np.maximum(target - S, 0.0)
        eat = np.where(meal, np.minimum(E_on * dt, room), 0.0)
        S = S + eat
        x = r * np.sqrt(S)
        dS = np.minimum(x * dt, S)
        S = S - dS
        D = np.clip(D + dt - dS, 0.0, D_cap)
        if k >= nburn:
            sum_x += (dS / dt).sum()
            cnt += n
            empty += int((S < 0.01).sum())
            if (k - nburn) % 50 == 0:
                snaps.append(r * np.sqrt(S))
    xs = np.concatenate(snaps)
    duty = T_region_on / (T_region_on + T_region_off)
    return dict(T_on=T_region_on, T_off=T_region_off, E_on=E_on, avail=m / gap_in * duty,
                G=G, phi=phi, mean=sum_x / cnt, empty=empty / cnt, snap_mean=xs.mean(),
                cv=xs.std() / max(xs.mean(), 1e-9), p95=np.quantile(xs, 0.95),
                p_gt1=(xs > 1.0).mean())


if __name__ == "__main__":
    main()

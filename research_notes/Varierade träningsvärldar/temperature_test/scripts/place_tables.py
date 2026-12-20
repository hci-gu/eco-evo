"""Year-3 placement, actions, diets and levels of every recorded arm (resume 404).

`place_tables.py reduce RAW_DIR` reads each raw pl_*.npz of infer_place.py once
(one process per file) and writes ../data/placement_year3.npz: the year-3 mean
map per group, the decision makers' action shares (move, rest, eat) and the
diet flows. `place_tables.py` prints the tables from that file."""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "placement_year3.npz")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
LO, HI = 2 * 1460, 3 * 1460   # year 3


def reduce_run(path):
    with np.load(path) as d:
        ids, dms, t = list(d["ids"]), list(d["dm_ids"]), d["ticks"]
        maps, acts, diets = d["maps"], d["acts"], d["diets"]
    assert t[-1] == HI, (path, t[-1])
    lo = int(np.searchsorted(t, LO))          # the book at tick 2920 exactly
    assert t[lo] == LO, (path, t[lo])
    a = acts[-1] - acts[lo]
    a = a[:, 1:] / a[:, 1:].sum(1, keepdims=True)
    return (os.path.basename(path)[3:-4], ids, dms,
            maps[lo + 1:].mean(0, dtype=np.float64).astype(np.float32),
            a, diets[-1] - diets[lo])


def reduce(raw):
    paths = sorted(p for p in glob.glob(os.path.join(raw, "pl_*.npz")))
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(reduce_run, paths))
    assert all(r[1] == rows[0][1] and r[2] == rows[0][2] for r in rows)
    np.savez_compressed(DATA, runs=np.array([r[0] for r in rows]),
                        ids=np.array(rows[0][1]), dm_ids=np.array(rows[0][2]),
                        maps=np.stack([r[3] for r in rows]),
                        actions=np.stack([r[4] for r in rows]),
                        diets=np.stack([r[5] for r in rows]))


def tables():
    with np.load(DATA) as d:
        runs, ids, dms = list(d["runs"]), list(d["ids"]), list(d["dm_ids"])
        maps, acts, diets = d["maps"].astype(float), d["actions"], d["diets"]
    depth = np.load(os.path.join(REPO, "maps", "depth.npz"))["depth"].reshape(-1)
    cls = [depth < 100, (depth >= 100) & (depth < 150),
           (depth >= 150) & (depth < 250), depth >= 250]
    print("YEAR 3. B t; share of B over beds <100 / 100-150 / 150-250 / >=250 m;"
          " mean bed depth m; actions move / rest / eat")
    for g in dms:
        print("\n" + g)
        for r, run in enumerate(runs):
            m = maps[r, ids.index(g)]
            p = m / m.sum()
            print(f"  {run:18} {m.sum():9.1f}  "
                  + " ".join(f"{p[c].sum():.3f}" for c in cls)
                  + f"  {(p * depth).sum():6.1f} | "
                  + " ".join(f"{x:.3f}" for x in acts[r, dms.index(g)]))
    print("\nTotals, microzooplankton and the two algae layers")
    for r, run in enumerate(runs):
        print(f"  {run:18} " + " ".join(
            f"{g[:12]} {maps[r, ids.index(g)].sum():9.0f}" for g in
            ("microzooplankton", "phytoplankton", "subsurface_phytoplankton")))
    print("\nShare of the year-3 distribution that sits elsewhere, 0.5 sum |p1 - p2|")
    pairs = [("f132_p0_o0_s12", "f132_p0_o0_s13"), ("f131_p0_s12", "f131_p0_s13"),
             ("f132_p0_o0_s12", "f132_p0_o4_s12"), ("f132_p0_o0_s12", "f132_p0_om4_s12"),
             ("f132_p0_o0_s12", "fish_o4"), ("f132_p0_o4_s12", "fish_o4"),
             ("f132_p0_o0_s12", "zoo_o4"),
             ("f132_p4_o4_s12", "f132_p4_o0_s12"), ("f132_pm4_om4_s12", "f132_pm4_o0_s12"),
             ("f132_p0_o0_s12", "f132_p4_o0_s12"), ("f132_p0_o0_s12", "f132_pm4_o0_s12"),
             ("f131_p0_s12", "f131_p4_s12"), ("f131_p0_s12", "f132_p0_o0_s12")]
    print(" " * 36 + " ".join(f"{g[:7]:>7}" for g in dms))
    for a, b in pairs:
        row = []
        for g in dms:
            p, q = (maps[runs.index(x), ids.index(g)] for x in (a, b))
            row.append(0.5 * np.abs(p / p.sum() - q / q.sum()).sum())
        print(f"{a:17} {b:17} " + " ".join(f"{x:7.3f}" for x in row))
    print("\nYear-3 intake, t (and diet shares above 2 %)")
    for g in dms:
        print(g)
        for r, run in enumerate(runs):
            x = diets[r, ids.index(g)]
            print(f"  {run:18} {x.sum():10.0f}  " + " ".join(
                f"{ids[j][:9]} {x[j] / x.sum():.3f}" for j in np.argsort(-x)
                if x[j] / x.sum() > 0.02))


if __name__ == "__main__":
    reduce(sys.argv[2]) if sys.argv[1:2] == ["reduce"] else tables()

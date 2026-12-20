"""Apply CRITERION.md to the four runs' 1-year files.

    verdict.py DATA_DIR            reads V, C, Y131, Y130 as NAME_1y.npz
    verdict.py --selftest          the rule on invented rewards
"""
import os
import sys

import numpy as np

FILES = {"V": "fix132_u550", "C": "fix133_u550", "Y131": "fix131_u1260", "Y130": "fix130_u1133"}
FAMILIES = {"temperature": ["T-3", "T+3", "T+5"],
            "outside density": ["plankt x0.5", "plankt x2", "mackerel x0.5", "mackerel x2"]}
MIN = 0.02


def judge(R, conditions, groups):
    """``R[run]`` = [condition, day, group]. Returns rows and family verdicts."""
    conditions = list(conditions)
    t = conditions.index("today")
    mean = {k: v.mean(1) for k, v in R.items()}
    D = mean["V"] - mean["C"]
    G_day = (R["V"] - R["C"]) - (R["V"] - R["C"])[t]
    G = G_day.mean(1)
    plain = [k for k in R if k != "V"]
    spread = np.zeros_like(D)
    for i, a in enumerate(plain):
        for b in plain[i + 1:]:
            d = mean[a] - mean[b]
            spread = np.maximum(spread, np.abs(d - d[t]))
    floor = np.maximum(np.maximum(spread, np.abs(D[t])), MIN)
    need = int(np.ceil(0.75 * G_day.shape[1]))
    gain = (G > floor) & (D >= MIN) & ((G_day > 0).sum(1) >= need)
    loss = (G < -floor) & (D <= -MIN) & ((G_day < 0).sum(1) >= need)
    verdicts = {}
    for family, names in FAMILIES.items():
        rows = [conditions.index(c) for c in names]
        loses = loss[rows].any(0)
        gains = (gain[rows].sum(0) >= 2) & ~loses
        n, m = int(gains.sum()), int(loses.sum())
        word = ("SUPPORTED" if n >= 2 and m == 0 else "MIXED" if n and m
                else "AGAINST" if m >= 2 and n == 0 else "NOT SHOWN")
        verdicts[family] = (word, [g for g, x in zip(groups, gains) if x],
                            [g for g, x in zip(groups, loses) if x])
    return dict(D=D, G=G, spread=spread, floor=floor, gain=gain, loss=loss), verdicts


def report(R, conditions, groups):
    r, verdicts = judge(R, conditions, groups)
    print("D = V - C, G = D - D(today), floor; + gain, - loss")
    for d, g in enumerate(groups):
        print("\n" + g)
        for c, name in enumerate(conditions):
            mark = "+" if r["gain"][c, d] else "-" if r["loss"][c, d] else " "
            print(f"  {name:14} " + " ".join(f"{k} {R[k].mean(1)[c, d]:+.3f}" for k in R)
                  + f" | D {r['D'][c, d]:+.3f}" + ("" if name == "today" else
                  f"  G {r['G'][c, d]:+.3f}  spread {r['spread'][c, d]:.3f}"
                  f"  floor {r['floor'][c, d]:.3f} {mark}"))
    print()
    for family, (word, gains, losses) in verdicts.items():
        print(f"{family}: {word}  gains {gains or '-'}  losses {losses or '-'}")
    return verdicts


def main(folder):
    Z = {k: dict(np.load(os.path.join(folder, f"{n}_1y.npz"))) for k, n in FILES.items()}
    ref = Z["V"]
    for k, z in Z.items():
        for key in ("conditions", "days", "dm_ids", "ids", "ticks", "warm", "fishing", "grid"):
            assert np.array_equal(z[key], ref[key]), (k, key)
        assert not len(z["swaps"]), (k, "a swap run is not one of the four sets")
    assert int(ref["ticks"]) == 1460 and len(ref["days"]) == 4
    assert bool(Z["V"]["slot"]) and bool(Z["C"]["slot"])
    conditions, groups = list(ref["conditions"]), list(ref["dm_ids"])
    report({k: z["reward"] for k, z in Z.items()}, conditions, groups)
    t = conditions.index("today")
    ids = list(ref["ids"])
    print("\nCost today: ln(V / C) of the year-mean biomass, * beyond 0.10")
    for i, g in enumerate(ids):
        x = np.log(Z["V"]["totals"][t, :, 0, i].mean() / Z["C"]["totals"][t, :, 0, i].mean())
        print(f"  {g:26} {x:+.3f}{' *' if abs(x) > 0.10 else ''}")
    print("\nBeside it: ln(V / C) of E_0, of the year-mean energy, and of the year's starved tonnes")
    k = list(ref["loss_order"]).index("starvation")
    for d, g in enumerate(groups):
        print(f"  {g}")
        for c, name in enumerate(conditions):
            v, w = Z["V"], Z["C"]
            e0, e = (np.log(v[q][c, :, d].mean() / w[q][c, :, d].mean()) for q in ("e0", "energy"))
            s = [z["loss"][c, :, k, ids.index(g)].mean() for z in (v, w)]
            print(f"    {name:14} E0 {e0:+.3f}  mean E {e:+.3f}  starved t V {s[0]:.1f} C {s[1]:.1f}")


def selftest():
    cond = ["today"] + sum(FAMILIES.values(), [])
    groups = list("abcdefgh")
    rng = np.random.default_rng(0)

    def runs(noise=0.002):
        return {k: rng.normal(0, noise, (len(cond), 4, 8)) for k in FILES}

    def words(R):
        return [v[0] for v in judge(R, cond, groups)[1].values()]
    R = runs()
    assert words(R) == ["NOT SHOWN"] * 2
    R["V"] += np.linspace(-1, 1, 8)                     # constant difference: never a gain
    assert words(R) == ["NOT SHOWN"] * 2
    R = runs(); R["V"][1:3, :, :2] += 0.1               # two groups, two temperatures
    assert words(R) == ["SUPPORTED", "NOT SHOWN"]
    R["V"][3, :, 5] -= 0.1                              # and one loses
    assert words(R) == ["MIXED", "NOT SHOWN"]
    R = runs(); R["V"][1:3, :, 0] += 0.1                # one group alone
    assert words(R) == ["NOT SHOWN"] * 2
    R = runs(); R["V"][4, :, :2] -= 0.1
    assert words(R) == ["NOT SHOWN", "AGAINST"]
    R = runs(); R["V"][1:3, :, :2] += 0.1; R["Y130"][1:3, :, :2] += 0.15  # untrained spread wider
    assert words(R) == ["NOT SHOWN"] * 2
    R = runs(); R["V"][1:3, :, :2] += 0.1; R["V"][:, :, :2] -= 0.5        # better than today, still worse
    assert words(R) == ["NOT SHOWN"] * 2
    R = runs(); R["V"][1:3, :2, :2] += 0.3              # carried by two start days only
    R["V"][1:3, 2:, :2] -= 0.05
    assert words(R) == ["NOT SHOWN"] * 2
    print("selftest passed")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main(sys.argv[1])

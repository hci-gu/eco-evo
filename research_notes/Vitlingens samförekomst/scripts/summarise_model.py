"""Year means of model_overlap.py's snapshots. Usage: python3 -I summarise_model.py runs/model_60_2y.json ..."""
import json
import sys

M = [1.657, 1.391, 0.476, 0.315]   # the pair's depth access by class, box equal-cell mean 1 (see summary.md)
A = [0.2317, 0.2992, 0.3236, 0.1456]
B = [0.308, 0.441, 0.191, 0.060]   # field_diet FIELD_STAGE_BED_SHARES benthivores (adults)
W = [0.769, 0.204, 0.027, 0.001]   # field_diet FIELD_BED_SHARES whiting
print("calibration (copy P: field class shares, uniform inside a class): L_btw %.2f, with the depth access %.2f"
      % (sum(b * w / a for a, b, w in zip(A, B, W)), sum(m * b * w / a for m, a, b, w in zip(M, A, B, W))))
for path in sys.argv[1:]:
    S = json.load(open(path))["snapshots"]
    print(f"\n== {path}: {len(S)} snapshots, every 15 days")
    for key in ("all", "window", "window_eff"):
        for yr in (0, 1):
            s = [x[key] for x in S if yr * 365 <= x["day"] < (yr + 1) * 365]
            mean = lambda k: sum(v[k] for v in s) / len(s)
            col = lambda k, i: sum((v[k][i] or 0.0) for v in s) / len(s)
            fmt = lambda k: " ".join("%.2f" % col(k, i) for i in range(4))
            print(f"  {key:10s} yr{yr + 1}: L {mean('L'):.2f}  L_btw {mean('Lb'):.2f}  L_in {mean('Lin'):.2f}  "
                  f"L_in by class {fmt('Lk')}  shares benth {fmt('sx')}  whiting {fmt('sy')}")

"""Q/B and P/B of saithe (Pollachius virens; 'pollock' in NW Atlantic models) and the other water-column
members (spurdog / dogfish, hake, anglerfish / monkfish, ling, pollack) in EcoBase Ecopath models.
Parses the model XMLs as text (regex); executes nothing from them. Ecopath P/B is total mortality Z at
steady state, NOT somatic growth (kept apart in summary.md).

Usage: python3 -I ecobase_saithe.py <model_*.xml> [...]
"""
import re
import sys

PAT = re.compile(r"(?i)saithe|pollock|coalfish|pollachius|dogfish|spurdog|squalus|hake|merluccius|"
                 r"monk|angler|lophius|ling\b|molva|pollack|lyr|piscivor|large demersal|predatory")
seen = set()
for path in sys.argv[1:]:
    s = open(path, encoding="utf-8", errors="replace").read()
    if "<group>" not in s:
        print(f"{path.split('/')[-1]}: no group data")
        continue
    hdr = {t: (re.search(rf"<{t}>([^<]*)</{t}>", s) or [None, ""])[1]
           for t in ("model_number", "model_name", "model_year", "author")}
    key = (hdr["model_name"], hdr["model_year"], hdr["author"])
    if key in seen:
        continue
    seen.add(key)
    rows = []
    for g in s.split("<group>")[1:]:
        name = (re.search(r"<group_name>([^<]*)</group_name>", g) or [None, ""])[1]
        if not PAT.search(name):
            continue
        f = {t: (re.search(rf"<{t}>([-\d.eE]+)</{t}>", g) or [None, "nan"])[1]
             for t in ("biomass", "pb", "qb", "ee", "gs")}
        try:
            pq = float(f["pb"]) / float(f["qb"])
        except (ValueError, ZeroDivisionError):
            pq = float("nan")
        rows.append(f"    {name}: B {float(f['biomass']):.4g} | P/B {float(f['pb']):.3g} | Q/B {float(f['qb']):.3g}"
                    f" | P/Q {pq:.3f} | EE {float(f['ee']):.3g} | unassim {f['gs']}")
    if rows:
        print(f"== {path.split('/')[-1]}: {hdr['model_name']} {hdr['model_year']} ({hdr['author'].strip()[:40]})")
        print("\n".join(rows))

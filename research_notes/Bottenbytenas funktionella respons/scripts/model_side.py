"""Model side of the bed-prey functional response at today's library (B2, 2026-12-01).

Shared-handling multi-prey Holling II (section 242, all prey attacked: T = 1, p = 1):
  I_bed = sum_j a_j A_j / (1 + sum_k a_k h_k A_k)    per tonne of predator per tick,
A_j the accessible biomass (infauna: exposed share of the refuge; epifauna and
Nephrops: accessible_fraction). x_j = a_j h_j A_j, X_bed = sum x_j.
Elasticity of total bed intake to a common scaling of all bed prey: 1/(1 + X_bed).
Ingestion q10 scales a and 1/h together, so x is season-free.
Box-mean start densities from mareld2.yaml (inference_initial_biomass / 3600 km2).
Usage: python3 -I model_side.py <repo_root>
"""
import sys, os
import yaml

root = sys.argv[1]
L = yaml.safe_load(open(os.path.join(root, "fgconfig/fg_library.yaml")))
M = yaml.safe_load(open(os.path.join(root, "mareld2.yaml")))
inter = L["interaction_definitions"]
AREA = 3600.0

start = {}
for sec in ("decision_makers", "non_decision_makers"):
    for g in M.get(sec, []) or []:
        if "inference_initial_biomass" in g:
            start[g["group_id"]] = g["inference_initial_biomass"] / AREA


def species(fid):
    for sp in L.get("species_definitions", {}).values() if isinstance(L.get("species_definitions"), dict) else []:
        pass
    return None


def ndm_param(gid, key):
    for k in ("species_definitions", "species"):
        d = L.get(k)
        if isinstance(d, dict) and gid in d:
            return d[gid].get(key)
    return None


exposed = ndm_param("benthic_infauna", "exposed_share") or 0.2
print(f"start densities t/km2: infauna {start['benthic_infauna']:.1f} (exposed share {exposed}), "
      f"epifauna {start['mobile_epifauna']:.2f}, Nephrops {start['norway_lobster']:.2f}")


def pair(pred, prey):
    return inter[f"{pred}_preys_on_{prey}"]


def acc(prey, p):
    B = start[prey]
    if prey == "benthic_infauna":
        B *= exposed
    return B * p.get("accessible_fraction", 1.0)


for pred, preys in (("benthivorous_fish", ["benthic_infauna", "mobile_epifauna", "norway_lobster"]),
                    ("whiting", ["mobile_epifauna"])):
    print(f"\n== {pred}")
    X = 0.0
    rows = []
    for prey in preys:
        p = pair(pred, prey)
        a, h = p["max_intake_rate"], p["handling_time"]
        A = acc(prey, p)
        x = a * h * A
        X += x
        rows.append((prey, a, h, A, x))
        print(f"  {prey:16s} a {a:.4g} h {h:6.1f} A {A:7.3f} t/km2  x {x:7.2f}")
    e = 1.0 / (1.0 + X)
    print(f"  X_bed {X:.1f}; elasticity of total bed intake {e:.4f}; share of ceiling while foraging {X/(1+X):.3f}")
    for q in (0.9, 0.45, 0.3, 0.1, 0.03):
        r = (q * X / (1 + q * X)) / (X / (1 + X))
        print(f"  all bed prey x{q:<5}: intake ratio {r:.3f}")
    print("  half-saturation of the bed set (X = 1) at today's mix: all bed prey x"
          f"{1.0 / X:.4f} of today")

"""Section 298: field_diet.potential_ration and budget_gate's potential-ration rows."""
import os
import subprocess
import sys

import numpy as np
import pytest

from lib.diagnostics.field_diet import potential_ration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_single_prey_is_holling_type_ii():
    a, h, b = 0.02, 3.0, 5.0
    total, per_prey, ceil = potential_ration([[a]], [h], [[b]], [1.0], ticks_per_year=100)
    assert total == pytest.approx(a * b / (1 + a * h * b) * 100)
    assert per_prey[0] == pytest.approx(total)
    assert ceil == pytest.approx(a * h * b / (1 + a * h * b))


def test_shared_handling_and_ceiling_bound():
    attack = np.array([[0.5, 0.01], [0.3, 0.02]])
    prey = np.array([[40.0, 2.0], [10.0, 1.0]])
    handling = np.array([2.0, 4.0])
    total, per_prey, ceil = potential_ration(attack, handling, prey, [0.5, 0.5], ticks_per_year=1)
    lam = attack * prey
    denom = 1 + (handling[:, None] * lam).sum(0)
    assert per_prey == pytest.approx((lam / denom * 0.5).sum(1))
    # handling time spent never exceeds the tick
    assert (per_prey * handling).sum() <= 1.0
    assert 0.0 < ceil < 1.0


def test_monotone_in_attack_and_interference_lowers():
    prey, h, w = [[3.0, 8.0]], [2.0], [0.3, 0.7]
    lo = potential_ration([[0.01, 0.01]], h, prey, w)[0]
    hi = potential_ration([[0.05, 0.05]], h, prey, w)[0]
    assert hi > lo
    crowded = potential_ration([[0.05, 0.05]], h, prey, w, interference=0.1, predator=[2.0, 2.0])[0]
    assert crowded < hi


def test_type3_and_weights():
    a, h, b = 0.01, 1.0, 4.0
    t3 = potential_ration([[a]], [h], [[b]], [1.0], type3=[True], ticks_per_year=1)[0]
    assert t3 == pytest.approx(a * b * b / (1 + a * h * b * b))
    # weights pick the cell
    only_second = potential_ration([[a, a]], [h], [[1.0, 9.0]], [0.0, 1.0], ticks_per_year=1)[0]
    assert only_second == pytest.approx(a * 9.0 / (1 + a * h * 9.0))


def test_budget_gate_prints_the_potential_rows():
    out = subprocess.run([sys.executable, os.path.join(ROOT, 'tools', 'probes', 'budget_gate.py')],
                         capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    text = out.stdout
    assert "potential ration at the field spread vs field Q/B (section 298)" in text
    tail = text.split("(section 298)")[1]
    assert "predatory_fish (saithe, GOV in the box)" in tail
    assert "Potential ration" in tail


def test_design_density_reads_the_library_targets():
    # Section 348: the planktivores' July total is the manifest 4.72 (the
    # summer HERAS level the target was built from), their annual mean 3.62;
    # the water column and mackerel average to their outside_density; a
    # group without a season keeps its start density.
    import yaml
    from lib.diagnostics.field_diet import design_density
    from lib.config.config_loader import load_project_library   # section 375
    lib = load_project_library(os.path.join(ROOT, 'mareld2.yaml'))['species_definitions']
    assert design_density(lib['planktivorous_fish'], 4.7222, month=6) == pytest.approx(4.72, abs=0.01)
    assert design_density(lib['planktivorous_fish'], 4.7222) == pytest.approx(3.62, abs=0.01)
    assert design_density(lib['predatory_fish'], 0.6167) == pytest.approx(0.617, rel=1e-3)
    assert design_density(lib['mackerel'], 0.85) == pytest.approx(0.85, rel=1e-3)
    assert design_density(lib['benthivorous_fish'], 1.5278, month=3) == 1.5278


def test_ticks_along_the_cell_axis_give_the_per_tick_mean():
    # Section 350: budget_gate lays a month's ticks along the cell axis (weights / n_ticks) so one call returns the
    # mean of the per-tick responses (not, in general, the response at the month-mean a and h).
    rng = np.random.default_rng(3)
    P, C, T = 3, 5, 7
    a = rng.uniform(0.001, 0.05, (T, P, C)) * np.array([1.0, 0.1, 3.0])[None, :, None]
    h = rng.uniform(50.0, 300.0, (T, P))
    b = rng.uniform(0.5, 9.0, (P, C))
    w = rng.dirichlet(np.ones(C))
    own = rng.uniform(0.1, 1.0, C)
    each = [potential_ration(a[t], h[t], b, w, interference=0.1, predator=own, ticks_per_year=1460)[0]
            for t in range(T)]
    flat_a = np.concatenate([a[t] for t in range(T)], axis=1)
    flat_h = np.concatenate([np.repeat(h[t][:, None], C, axis=1) for t in range(T)], axis=1)
    flat = potential_ration(flat_a, flat_h, np.tile(b, T), np.tile(w / T, T), interference=0.1,
                            predator=np.tile(own, T), ticks_per_year=1460)[0]
    assert flat == pytest.approx(np.mean(each), rel=1e-12)

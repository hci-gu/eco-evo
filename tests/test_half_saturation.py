"""Pair-level attack rate: half-saturation without moving the ceiling.

Section 134: a pair may carry its own ``max_intake_rate`` (the Holling
attack rate a). The ceiling of f(B) = a B / (1 + a h B) is 1/h; a sets the
half-saturation 1/(a h). zooplankton -> phytoplankton uses a = 0.0125,
h = 4: ceiling 0.25 t/t/tick, half-saturation 20 t/km2.
"""
import os
import sys

import numpy as np
import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from lib.config.config_loader import setup_full_mareld_mvp  # noqa: E402
from lib.environments.ecosystem import EcosystemEnvironment  # noqa: E402
from lib.environments.ecosystem_env.interactions import holling_a_eff  # noqa: E402
from lib.world.energy_balance import intake_ceiling  # noqa: E402


def _env():
    fgs = setup_full_mareld_mvp(grid_size=(4, 4), seed=0, spawn_seed=0)
    return EcosystemEnvironment({'width': 4, 'height': 4}, fgs, {})


def test_intake_ceiling_is_one_over_handling_time():
    assert intake_ceiling(0.0125, 4.0) == pytest.approx(0.25)
    assert intake_ceiling(0.15, 0.0) == pytest.approx(0.15)  # linear response


def test_pair_attack_rate_reaches_the_runtime_matrix():
    env = _env()
    i = env.dm_ids.index('zooplankton')
    j = env.global_fg_order.index('phytoplankton')
    a, h = float(env.max_intake_mat[i, j]), float(env.handling_time_mat[i, j])
    # Section 202: Type III, a per (t/km2)^2 at the 10 m reference depth
    # (no calendar here, so the mixed-layer scale is inert); half-
    # saturation 1/sqrt(a h) = 2.9 t/km2. Section 177 had Type II 0.05 /
    # 5 t/km2, section 134 0.0125 / 20.
    assert a == pytest.approx(0.03)
    assert 1.0 / np.sqrt(a * h) == pytest.approx(2.887, rel=1e-3)
    # The ceiling is the species max_intake_rate, unchanged.
    assert 1.0 / h == pytest.approx(
        float(env.fgs['zooplankton'].params['max_intake_rate']))
    # Half the ceiling at the half-saturation density (Type III).
    k = 1.0 / np.sqrt(a * h)
    half = float(holling_a_eff(a, h, k, 1.0))
    assert half == pytest.approx(0.125, rel=1e-5)


def test_pairs_without_override_keep_the_species_rate():
    # Every checked DM pair carries its own a since section 220, so the
    # fallback is checked on a copy with one override removed.
    from lib.config.config_loader import load_config
    lib = load_config(os.path.join(_ROOT, 'fgconfig', 'fg_library.yaml'))
    pair = lib['interaction_definitions']['planktivorous_fish_preys_on_zooplankton']
    pair.pop('max_intake_rate')
    fgs = setup_full_mareld_mvp(grid_size=(4, 4), seed=0, spawn_seed=0,
                                library_config=lib)
    env = EcosystemEnvironment({'width': 4, 'height': 4}, fgs, {})
    i = env.dm_ids.index('planktivorous_fish')
    j = env.global_fg_order.index('zooplankton')
    assert float(env.max_intake_mat[i, j]) == pytest.approx(
        float(env.fgs['planktivorous_fish'].params['max_intake_rate']))


def test_fish_pairs_carry_the_encounter_theory_rates():
    # Section 220: a from encounter theory per fish pair, read by the engine;
    # since 223.15 the benthic pairs carry the exposure factor e (a_enc x e)
    # and the benthivores eat Nephrops (norway_lobster) at the encounter a.
    # Section 223.26: the predators split into whiting (bed) and the water
    # column, and every a is per tonne of the WHOLE predator group.
    # Section 228: mackerel and horse mackerel are their own group; the
    # water column's a are per tonne of the rest. Section 232: whiting ->
    # epifauna x the vertical overlap H_bed / H_whiting; 232.2: benthivores
    # -> planktivores with the reconciled herring overlap and membership 0.377;
    # 249: benthivores -> whiting by membership 0.320 instead of the gape phi.
    # Section 269: one vision rule (rule A) and the band overlap (one search
    # profile per member, shared by all its prey) on every visual fish pair;
    # the benthivores' bed pairs x their bed-contact share of search time.
    # Section 270: every fish -> fish pair x the per-encounter capture p of a
    # hungry predator / the old per-strike 0.2 (0.3) and the schooling factor
    # at the new p; water column -> benthivores also hake out, stage p, the
    # adults' bed share and ling's activity and window.
    env = _env()
    expected = {
        ('planktivorous_fish', 'zooplankton'): 0.0122,
        ('benthivorous_fish', 'benthic_infauna'): 0.0256,
        ('benthivorous_fish', 'mobile_epifauna'): 0.11,
        ('whiting', 'mobile_epifauna'): 0.0116,
        ('benthivorous_fish', 'norway_lobster'): 0.308,
        ('benthivorous_fish', 'planktivorous_fish'): 0.02939,  # 299: Ke 0.002
        ('benthivorous_fish', 'whiting'): 0.0464,  # 251: whiting's own band share; 299
        ('predatory_fish', 'planktivorous_fish'): 0.02864,
        ('mackerel', 'planktivorous_fish'): 0.04579,
        ('whiting', 'planktivorous_fish'): 0.06425,
        # Section 245: krill is its own group; the zooplankton pairs keep
        # their copepod part (water column x 0.13, whiting x 0.06) and
        # mackerel's is the measured clearance (biting + filtering).
        ('predatory_fish', 'zooplankton'): 3.13e-05,
        ('mackerel', 'zooplankton'): 0.00084,
        ('whiting', 'zooplankton'): 0.000138,
        ('planktivorous_fish', 'krill'): 0.0225,  # 262: field bed-depth evidence; 299
        ('benthivorous_fish', 'krill'): 0.0072,
        ('predatory_fish', 'krill'): 0.0123,
        ('mackerel', 'krill'): 0.00398,
        ('whiting', 'krill'): 0.0455,
        ('predatory_fish', 'benthivorous_fish'): 0.1179,
        ('whiting', 'benthivorous_fish'): 0.2687,
        ('predatory_fish', 'whiting'): 0.1065,
        ('predatory_fish', 'mackerel'): 3.407e-05,
    }
    # Section 296: the measured-a level, one factor per predator on every
    # pair (the values above are the encounter chain's). Section 299: the
    # gadoid-eye Ke 0.002 lx re-derives 13 visual pairs (the chain values
    # above), and whiting's factor (the water column's follows) is x0.154.
    measured = {'planktivorous_fish': 0.36, 'whiting': 0.154, 'predatory_fish': 0.154}
    # Section 346 (B1, the consistent rule; supersedes 340): each fish group's
    # level set to its field ration per DAY in gross MJ; 348 at the designed
    # month densities. Since section 350 (in the library): copy P, one factor
    # PER PAIR on the chain a (each booked pair's potential = the group ration
    # x its booked diet share), at the per-tick potential (research_notes/
    # "Motestakt ur magar" calibrate_perpair.py, rule350/perpair/factors.json;
    # water column -> mackerel capped at the chain a). Section 351: the six
    # benthivore factors re-run at Q/B 4.9612 (research_notes/"Bottenfiskens
    # budget 351"/reclose/perpair/factors.json); the water column's on the bottom
    # layer (research_notes/"Vattenpelarens budget"/layer351/perpair/factors.json).
    # Section 353: whiting's five factors re-run with whiting -> benthivores re-booked
    # 0.0175 (research_notes/"Ombokning av bottenfiskens predation"/runs/W_mid).
    # Section 357: the benthivores' and the water column's factors re-run with both -> whiting
    # pairs re-booked 0.13 (research_notes/"Vitlingens design"/rebook/perpair/factors.json).
    # Section 359: the zooplankton predators' factors from the copy P re-run with the zooplankton at A17's
    # annual mean (research_notes/"Planktivorernas niva" (a-ring) rebook/perpair/factors.json).
    # Section 363: benthivores, planktivores and water column at the engine's own need (option B;
    # research_notes/"Planktivorernas niva" (a-ring) optionB/perpair/factors.json).
    per_pair = {
        ('benthivorous_fish', 'benthic_infauna'): 0.009838562883122222,
        ('benthivorous_fish', 'krill'): 0.008544970453132437,
        ('benthivorous_fish', 'mobile_epifauna'): 0.01007198480143535,
        ('benthivorous_fish', 'norway_lobster'): 0.004646229657979303,
        ('benthivorous_fish', 'planktivorous_fish'): 0.01246505890512327,
        ('benthivorous_fish', 'whiting'): 0.004475328210751777,
        ('mackerel', 'krill'): 0.08254591645529585,
        ('mackerel', 'planktivorous_fish'): 0.0997521350952529,
        ('mackerel', 'zooplankton'): 0.3544110824752802,
        ('planktivorous_fish', 'krill'): 0.12517820268729543,
        ('planktivorous_fish', 'zooplankton'): 0.15155087801803913,
        ('predatory_fish', 'benthivorous_fish'): 0.4638493763697811,
        ('predatory_fish', 'krill'): 0.6444841182460535,
        ('predatory_fish', 'mackerel'): 1.0,
        ('predatory_fish', 'planktivorous_fish'): 0.9117773639701049,
        ('predatory_fish', 'whiting'): 0.923696321482048,
        ('predatory_fish', 'zooplankton'): 1.0,
        ('whiting', 'benthivorous_fish'): 0.05887660227754078,
        ('whiting', 'krill'): 0.0914463159304654,
        ('whiting', 'mobile_epifauna'): 0.5855240727590715,
        ('whiting', 'planktivorous_fish'): 0.2020705959299471,
        ('whiting', 'zooplankton'): 1.0,
    }

    def b1(pred, prey):
        return per_pair[(pred, prey)]
    for (pred, prey), a in expected.items():
        i = env.dm_ids.index(pred)
        j = env.global_fg_order.index(prey)
        assert float(env.max_intake_mat[i, j]) == pytest.approx(
            a * measured.get(pred, 1.0) * b1(pred, prey), rel=1e-5)


def test_fish_pair_light_settings_keep_a_zero_threshold():
    # Section 220: 0 deg is a real threshold, not "unset" (falsy 0.0).
    # Section 269: the rule's night/day except where stomachs give it.
    # Section 270: the planktivore pairs' night/day x F_night / F_day of the
    # schooling factor (clupeids school by day).
    from lib.config.config_loader import load_config
    from lib.world import daylight
    inter = load_config(os.path.join(_ROOT, 'fgconfig', 'fg_library.yaml'))[
        'interaction_definitions']
    expected = {
        'planktivorous_fish_preys_on_zooplankton': (0.03, 0.0),  # 243.3
        'benthivorous_fish_preys_on_planktivorous_fish': (0.248, 0.0),  # 299
        'benthivorous_fish_preys_on_whiting': (0.182, 0.0),  # 251, 299
        'predatory_fish_preys_on_planktivorous_fish': (0.125, -5.0),  # 270, 299
        'mackerel_preys_on_planktivorous_fish': (0.16, -5.0),  # stomachs (228.4)
        'whiting_preys_on_planktivorous_fish': (0.34, -5.0),  # 270, 299
        'predatory_fish_preys_on_zooplankton': (0.51, -5.0),
        'mackerel_preys_on_zooplankton': (0.24, -5.0),  # night filtering (245)
        'planktivorous_fish_preys_on_krill': (0.57, 0.0),  # stomachs (245)
        'benthivorous_fish_preys_on_krill': (0.0519, 0.0),  # 253, 299
        'predatory_fish_preys_on_krill': (0.0367, 0.0),  # 253, 299
        'mackerel_preys_on_krill': (0.42, -5.0),
        'whiting_preys_on_zooplankton': (0.78, -5.0),
        'predatory_fish_preys_on_benthivorous_fish': (0.164, -5.0),
        'whiting_preys_on_benthivorous_fish': (0.56, -5.0),
        'predatory_fish_preys_on_whiting': (0.138, -5.0),
        'predatory_fish_preys_on_mackerel': (0.902, -5.0),
    }
    for key, (rho, theta) in expected.items():
        assert daylight.pair_settings(inter[key]) == pytest.approx((rho, theta))
    for key in ('benthivorous_fish_preys_on_benthic_infauna',
                'benthivorous_fish_preys_on_mobile_epifauna',
                'whiting_preys_on_mobile_epifauna',
                'whiting_preys_on_krill'):  # no light effect (245)
        assert daylight.pair_settings(inter[key]) is None
    at_zero = daylight.attack_multiplier(58.1, 6, 0.02, 0.0)
    at_minus8 = daylight.attack_multiplier(58.1, 6, 0.02, -8.0)
    assert not np.allclose(at_zero, at_minus8)

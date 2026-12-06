"""Planktivores below their design level: where do the tonnes go? (2026-12-05)

Frozen policies in the training tool's long-run probe world (as frozen_probe.py / model_overlap.py set it up:
60x60, unfished, warm-up re-anchored, the run's seed). Every tick each phase of the CPU tick is wrapped and the
planktivores' juvenile J and adult A totals are read before and after it, so every change of J and A is booked to
a phase: impacts, predation (per predator from the env's intake books, J part from intake_juvenile_by_pred_prey),
energy costs (material growth from today's food, starvation), movement, currents, population change before the
migration (M1, reserve growth, graduation J -> A), the migration (adults to the season target), the stage exchange
(recruit import into J, emigration, adult import), the extinction sweep. Also the migration target and the design
level T / (1 - start_share). Output per day in OUT.json; per year in the log. Since 2026-12-06 also each predator's total and its Lloyd
co-occurrence with J and with A (sum_c P J C / (sum P sum J)), per day.

Usage: python3 stage_budget.py CKPT RUN_CONFIG LIBRARY YEARS OUT.json
"""
import json, os, sys
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
import numpy as np, torch
from lib.runners import training_progress as tp
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import (environment as envmod, predation, movement, population_change,
                                            open_pool, stages, interactions)
from inference import load_policies_and_stats

ckpt, cfg_path, library, years, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
config = json.load(open(cfg_path)); config['library'] = os.path.abspath(library)
seed = int(config['seed']); torch.set_num_threads(4)
FID = 'planktivorous_fish'
with tp.evaluation_randomness(seed):
    env = tp.build_inference_env(config, seed)
with tp.evaluation_randomness(seed):
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights()
    env.softmax_temperature = float(config.get('temperature', 1.0))
    settle(env, config.get('warmup_ticks', 0), seed=seed)

    def ja():
        fg = env.fgs[FID]
        b = float(fg.biomass.astype(np.float64).sum())
        j = float(np.minimum(fg.juvenile, fg.biomass).astype(np.float64).sum())
        return j, b - j

    acc = {}
    def add(key, dj, da):
        a = acc.setdefault(key, [0.0, 0.0]); a[0] += dj; a[1] += da

    def wrap(mod, name, key):
        orig = getattr(mod, name)
        def f(*a, **k):
            j0, a0 = ja(); r = orig(*a, **k); j1, a1 = ja(); add(key, j1 - j0, a1 - a0); return r
        setattr(mod, name, f)
    wrap(envmod.impact_module, 'apply_impact_mortality', 'impacts')
    wrap(predation, 'apply_predation', 'predation')
    wrap(movement, 'apply_energy_costs', 'energy_costs')
    wrap(movement, 'apply_movement', 'movement')
    wrap(envmod.current_module, 'apply_currents', 'currents')
    wrap(open_pool, 'migrate', 'migration')
    wrap(stages, 'exchange', 'stage_exchange')
    wrap(population_change, 'apply_extinction_threshold', 'extinction')
    orig_pop = population_change.apply_population_change
    def pop(*a, **k):
        j0, a0 = ja()
        jj = acc.get('migration', [0, 0])[:]; ss = acc.get('stage_exchange', [0, 0])[:]
        r = orig_pop(*a, **k)
        j1, a1 = ja()
        dm = [acc.get('migration', [0, 0])[i] - jj[i] for i in range(2)]
        ds = [acc.get('stage_exchange', [0, 0])[i] - ss[i] for i in range(2)]
        add('pop_rest', j1 - j0 - dm[0] - ds[0], a1 - a0 - dm[1] - ds[1])
        col = env.global_fg_order.index(FID)
        add('graduation_est', -j0 * (1.0 - float(env.stage_keep[col])), j0 * (1.0 - float(env.stage_keep[col])))
        return r
    population_change.apply_population_change = pop

    fg = env.fgs[FID]
    season = env.open_dm_season.get(FID); total0 = env.open_dm_total[FID]
    col = env.global_fg_order.index(FID)
    tpd = int(round(24 / int(config.get('tick_hours', 6))))
    days = []
    pred_prev = {p: float(env.intake_by_pred_prey.get(p, {}).get(FID, 0.0)) for p in env.dm_ids}
    juv_book = env.__dict__.setdefault('intake_juvenile_by_pred_prey', {})
    jprev = {p: float(juv_book.get(p, {}).get(FID, 0.0)) for p in env.dm_ids}
    for t in range(years * 365 * tpd):
        env.step()
        if (t + 1) % tpd == 0:
            ti = interactions.light_index(env)
            target = total0 * (float(season[ti]) if season is not None else 1.0)
            share = float(env.stage_start[stages.year_tick(env), col])
            j, a = ja()
            pred = {}
            for p in env.dm_ids:
                tot = float(env.intake_by_pred_prey.get(p, {}).get(FID, 0.0))
                jv = float(env.__dict__.get('intake_juvenile_by_pred_prey', {}).get(p, {}).get(FID, 0.0))
                if tot - pred_prev[p] > 0 or jv - jprev[p] > 0:
                    pred[p] = [jv - jprev[p], tot - pred_prev[p] - (jv - jprev[p])]
                pred_prev[p], jprev[p] = tot, jv
            fill = float(fg.energy_reserve.astype(np.float64).sum()) / max(1e-9, (j + a) * float(fg.max_energy_reserve))
            # Each predator's total and its co-occurrence with J and A (Lloyd: sum_c P J / (sum P sum J / C)).
            Jc = np.minimum(fg.juvenile, fg.biomass).astype(np.float64); Ac = fg.biomass.astype(np.float64) - Jc
            C = Jc.size; predB, ovJ, ovA = {}, {}, {}
            for p in env.dm_ids:
                Pc = np.asarray(env.fgs[p].biomass, dtype=np.float64); Pt = Pc.sum(); predB[p] = float(Pt)
                if Pt > 0 and Jc.sum() > 0 and Ac.sum() > 0:
                    ovJ[p] = float((Pc * Jc).sum() * C / (Pt * Jc.sum())); ovA[p] = float((Pc * Ac).sum() * C / (Pt * Ac.sum()))
            days.append(dict(day=len(days), J=j, A=a, target=target, design=target / (1.0 - share), share=share,
                             fill=fill, flows={k: v[:] for k, v in acc.items()}, pred=pred, predB=predB,
                             ovJ=ovJ, ovA=ovA))
            acc.clear()
        if (t + 1) % (365 * tpd) == 0:
            json.dump(dict(cells=env.H * env.W, days=days), open(out, 'w'))
            y = (t + 1) // (365 * tpd); D = days[(y - 1) * 365:]
            Jm = np.mean([d['J'] for d in D]); Am = np.mean([d['A'] for d in D])
            print(f'year {y}: J {Jm:.0f} A {Am:.0f} J/B {Jm / (Jm + Am):.3f} (design {np.mean([d["share"] for d in D]):.3f}); '
                  f'A/target {np.mean([d["A"] / d["target"] for d in D]):.3f}; B/design '
                  f'{np.mean([(d["J"] + d["A"]) / d["design"] for d in D]):.3f}; fill {np.mean([d["fill"] for d in D]):.2f}', flush=True)
            keys = sorted({k for d in D for k in d['flows']})
            for k in keys:
                sj = sum(d['flows'].get(k, [0, 0])[0] for d in D); sa = sum(d['flows'].get(k, [0, 0])[1] for d in D)
                print(f'   {k:16s} J {sj / Jm:+8.3f} /yr per t J   A {sa / Am:+8.3f} /yr per t A', flush=True)
            for p in sorted({p for d in D for p in d['pred']}):
                sj = sum(d['pred'].get(p, [0, 0])[0] for d in D); sa = sum(d['pred'].get(p, [0, 0])[1] for d in D)
                print(f'   eaten by {p:18s} J {sj / Jm:7.3f}   A {sa / Am:7.3f}', flush=True)

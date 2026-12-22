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

Usage: python3 stage_budget_inf.py POLICY_DIR FISHING YEARS OUT.json [--recruit-scale X] [--jwindow K]

2026-12-22: the same books in the INFERENCE world of the 406 / 407 runs (climate_reward.build_env: day 306, seed
12, 60 d warm-up with the re-anchoring, currents on, the inference impact maps x FISHING), frozen policies from
POLICY_DIR. Test levers, in this script only (library, manifest and engine untouched):
  --recruit-scale X   the planktivores' recruit_import x X (patched in the temporary manifest copy)
  --jwindow K         an emulated juvenile window: after each tick's stage exchange the planktivores' J relaxes
                      towards its design level A_target x s / (1 - s) at K per year (export pro rata over the
                      cells' J, import pro rata with the cells' biomass, at the cell's own fill), booked as
                      'j_window'.
"""
import json, os, sys, tempfile
ROOT = '/home/simon/eco-evo'; sys.path.insert(0, ROOT); os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'research_notes', 'Varierade träningsvärldar', 'control_test', 'scripts'))
import numpy as np, torch
import climate_reward as CR
from lib.runners.warmup import settle
from lib.environments.ecosystem_env import (environment as envmod, predation, movement, population_change,
                                            open_pool, stages, interactions)
from inference import load_policies_and_stats

args = sys.argv[1:]
def opt(name, default):
    if name in args:
        k = args.index(name); v = float(args[k + 1]); del args[k:k + 2]; return v
    return default
RECRUIT, JWIN = opt('--recruit-scale', 1.0), opt('--jwindow', 0.0)
ckpt, fishing, years, out = args[0], float(args[1]), int(args[2]), args[3]
DAY, SEED, WARM = 306, 12, 240
torch.set_num_threads(3)
config = {'tick_hours': 6}
if RECRUIT != 1.0:
    _manifest = CR.manifest
    def manifest(folder, day, slot):
        path = _manifest(folder, day, slot)
        text = open(path).read()
        import re
        text, n = re.subn(r'(recruit_import: )0\.527\b', lambda m: m.group(1) + repr(0.527 * RECRUIT), text)
        assert n == 1, 'planktivore recruit_import not found'
        open(path, 'w').write(text)
        return path
    CR.manifest = manifest
FID = 'planktivorous_fish'
with tempfile.TemporaryDirectory() as folder:
    slot, _p, _m, _v = CR.load_set(folder, ckpt)
    env = CR.build_env(folder, DAY, SEED, slot, (60, 60), fishing)
if True:
    seed = SEED
    env.policies, env.obs_mean, env.obs_var = load_policies_and_stats(env, ckpt, verbose=False)
    env.rebuild_batched_weights()
    settle(env, WARM, seed=seed)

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
    if JWIN > 0.0:
        _exchange = stages.exchange
        def exchange_with_window(*a, **k):
            r = _exchange(*a, **k)
            fg = env.fgs[FID]; col = env.global_fg_order.index(FID)
            season = env.open_dm_season.get(FID)
            target_a = env.open_dm_total[FID] * (float(season[interactions.light_index(env)]) if season is not None else 1.0)
            sh = float(env.stage_start[stages.year_tick(env), col])
            b = fg.biomass.astype(np.float64); jv = np.minimum(fg.juvenile, fg.biomass).astype(np.float64)
            res = fg.energy_reserve.astype(np.float64)
            jt = jv.sum()
            dj = (target_a * sh / (1.0 - sh) - jt) * (1.0 - np.exp(-JWIN / 1460.0))
            fill = np.where(b > 0, res / np.maximum(b, 1e-30), 0.0)             # MJ per tonne in the cell
            if dj < 0 and jt > 0:
                delta = jv * (dj / jt)
            else:
                w = b / b.sum() if b.sum() > 0 else np.full(b.shape, 1.0 / b.size)
                delta = dj * w
                fill = np.where(b > 0, fill, float(fg.max_energy_reserve) * 0.7)
            fg.biomass[...] = (b + delta).astype(fg.biomass.dtype)
            fg.juvenile[...] = (jv + delta).astype(fg.juvenile.dtype)
            fg.energy_reserve[...] = (res + delta * fill).astype(fg.energy_reserve.dtype)
            add('j_window', float(delta.sum()), 0.0)
            return r
        stages.exchange = exchange_with_window
    orig_pop = population_change.apply_population_change
    def pop(*a, **k):
        j0, a0 = ja()
        jj = acc.get('migration', [0, 0])[:]; ss = acc.get('stage_exchange', [0, 0])[:]
        ww = acc.get('j_window', [0, 0])[:]
        r = orig_pop(*a, **k)
        j1, a1 = ja()
        dm = [acc.get('migration', [0, 0])[i] - jj[i] for i in range(2)]
        ds = [acc.get('stage_exchange', [0, 0])[i] - ss[i] for i in range(2)]
        dw = [acc.get('j_window', [0, 0])[i] - ww[i] for i in range(2)]
        add('pop_rest', j1 - j0 - dm[0] - ds[0] - dw[0], a1 - a0 - dm[1] - ds[1] - dw[1])
        col = env.global_fg_order.index(FID)
        add('graduation_est', -j0 * (1.0 - float(env.stage_keep[col])), j0 * (1.0 - float(env.stage_keep[col])))
        return r
    population_change.apply_population_change = pop

    fg = env.fgs[FID]
    season = env.open_dm_season.get(FID); total0 = env.open_dm_total[FID]
    col = env.global_fg_order.index(FID)
    tpd = 4
    days = []
    pred_prev = {p: float(env.intake_by_pred_prey.get(p, {}).get(FID, 0.0)) for p in env.dm_ids}
    juv_book = env.__dict__.setdefault('intake_juvenile_by_pred_prey', {})
    jprev = {p: float(juv_book.get(p, {}).get(FID, 0.0)) for p in env.dm_ids}
    BOOKS = ('gain_growth', 'gain_growth_juvenile', 'gain_recruit', 'gain_exchange', 'loss_starvation',
             'loss_predation', 'loss_impact', 'loss_natural', 'loss_exchange', 'loss_emigration')
    book_prev = {name: float((getattr(env, name, None) or {}).get(FID, 0.0)) for name in BOOKS}
    SMOKE = int(os.environ.get('STAGE_SMOKE', '0'))
    for t in range(SMOKE or years * 365 * tpd):
        env.step()
        if SMOKE and (t + 1) % 4 == 0:
            j, a = ja(); ti = interactions.light_index(env)
            ta = total0 * (float(season[ti]) if season is not None else 1.0)
            sh = float(env.stage_start[stages.year_tick(env), col])
            r = float(fg.energy_reserve.astype(np.float64).sum())
            print(f'smoke tick {t + 1}: J {j:.1f} (target {ta * sh / (1 - sh):.1f}) A {a:.1f} (target {ta:.1f}) fill '
                  f'{r / ((j + a) * float(fg.max_energy_reserve)):.3f} min B {float(fg.biomass.min()):.4f} '
                  f'min J {float(fg.juvenile.min()):.4f} max J/B {float((fg.juvenile / np.maximum(fg.biomass, 1e-9)).max()):.3f} '
                  f'window {acc.get("j_window", [0, 0])[0]:+.1f}', flush=True)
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
            books = {}
            for name in BOOKS:
                cur = float((getattr(env, name, None) or {}).get(FID, 0.0))
                books[name] = cur - book_prev[name]; book_prev[name] = cur
            allB = {f: float(np.asarray(g.biomass, dtype=np.float64).sum()) for f, g in env.fgs.items()}
            days.append(dict(day=len(days), J=j, A=a, target=target, design=target / (1.0 - share), share=share,
                             fill=fill, flows={k: v[:] for k, v in acc.items()}, pred=pred, predB=predB,
                             ovJ=ovJ, ovA=ovA, books=books, allB=allB))
            acc.clear()
        if (t + 1) % (365 * tpd) == 0:
            json.dump(dict(cells=env.H * env.W, days=days), open(out, 'w'))
            y = (t + 1) // (365 * tpd); D = days[(y - 1) * 365:]
            Jm = np.mean([d['J'] for d in D]); Am = np.mean([d['A'] for d in D])
            print(f'year {y}: J {Jm:.0f} A {Am:.0f} J/B {Jm / (Jm + Am):.3f} (design {np.mean([d["share"] for d in D]):.3f}); '
                  f'A/target {np.mean([d["A"] / d["target"] for d in D]):.3f}; B/design '
                  f'{np.mean([(d["J"] + d["A"]) / d["design"] for d in D]):.3f}; fill {np.mean([d["fill"] for d in D]):.2f}', flush=True)
            bk = {name: sum(d['books'][name] for d in D) for name in BOOKS}
            print(f'   books /yr per t B: growth {bk["gain_growth"] / (Jm + Am):.3f} (into J {bk["gain_growth_juvenile"] / Jm:.3f} per t J), '
                  f'starvation {bk["loss_starvation"] / (Jm + Am):.3f}, natural {bk["loss_natural"] / (Jm + Am):.3f}, '
                  f'impact {bk["loss_impact"] / (Jm + Am):.3f}, predation {bk["loss_predation"] / (Jm + Am):.3f}; '
                  f'recruits {bk["gain_recruit"]:.0f} t', flush=True)
            first = days[0]['allB']
            print('   totals / start: ' + ' '.join(f'{f[:10]} {np.mean([d["allB"][f] for d in D]) / max(first[f], 1e-9):.2f}'
                                                   for f in first), flush=True)
            keys = sorted({k for d in D for k in d['flows']})
            for k in keys:
                sj = sum(d['flows'].get(k, [0, 0])[0] for d in D); sa = sum(d['flows'].get(k, [0, 0])[1] for d in D)
                print(f'   {k:16s} J {sj / Jm:+8.3f} /yr per t J   A {sa / Am:+8.3f} /yr per t A', flush=True)
            for p in sorted({p for d in D for p in d['pred']}):
                sj = sum(d['pred'].get(p, [0, 0])[0] for d in D); sa = sum(d['pred'].get(p, [0, 0])[1] for d in D)
                print(f'   eaten by {p:18s} J {sj / Jm:7.3f}   A {sa / Am:7.3f}', flush=True)

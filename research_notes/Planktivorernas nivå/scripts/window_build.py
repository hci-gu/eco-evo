"""Check of the built juvenile exchange (section 409) on the tensor engine.

    window_build.py POLICY_DIR OUT.npz --key on|off [--years 10] [--block 20]

The inference world of 406 / 407 (day 306, 60 d warm-up, currents on, today's
climate). Worlds in one batch: (fishing, seed) in WORLDS. ``--key on`` / ``off``
forces the planktivores' ``juvenile_stage.outside_exchange`` on or off in a
manifest copy, whatever mareld2.yaml carries (it sets the key since 409.7; the
recorded runs were made before, when ``off`` was the manifest as it stood).
After every block: every group's total, the planktivores' J, reserve and
design level; at every year end the cumulative books. See ../closure/BUILD_CHECK.md.
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "research_notes", "Varierade träningsvärldar", "control_test", "scripts"))
import climate_reward as CR  # noqa: E402
from lib.environments.ecosystem_env.loss_accounting import FLOW_BOOKS  # noqa: E402

DAY = 306
WORLDS = ((1.0, 12), (0.0, 12), (1.0, 13), (0.0, 13))      # (fishing, seed)
PLANK = "planktivorous_fish"
RECRUIT = "      recruit_import: 0.527\n"
KEY = "      outside_exchange: true\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies")
    p.add_argument("out")
    p.add_argument("--key", choices=("on", "off"), required=True)
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--block", type=int, default=20)
    a = p.parse_args()
    assert CR.YEAR % a.block == 0, "the block must divide the year"
    base_manifest = CR.manifest

    def manifest(folder, day, slot):
        path = base_manifest(folder, day, slot)
        text = open(path).read()
        assert text.count(RECRUIT) == 1 and text.count(KEY) <= 1, "mareld2.yaml changed layout"
        text = text.replace(KEY, "")
        open(path, "w").write(text.replace(RECRUIT, RECRUIT + KEY) if a.key == "on" else text)
        return path

    CR.manifest = manifest
    with tempfile.TemporaryDirectory() as folder:
        slot, policies, mean, var = CR.load_set(folder, a.policies)
        envs = [CR.build_env(folder, DAY, sd, slot, (60, 60), f) for f, sd in WORLDS]
    assert (envs[0].stage_outside_ids == [PLANK]) == (a.key == "on")
    m = CR.TensorEcosystem(envs[0], "auto")
    assert m.stage_outside_on == (a.key == "on")
    hidden_dim, layers, activation = CR._architecture(policies[m.dm_ids[0]])
    bank = CR.PolicyBank(m, hidden_dim=hidden_dim, hidden_layers=layers, activation=activation)
    bank.install([torch.cat([q.detach().reshape(-1) for q in policies[f].parameters()]).to(m.device)
                  for f in m.dm_ids])
    order = [list(envs[0].dm_ids).index(f) for f in m.dm_ids]
    mean, var = (m.tensor(np.asarray(x, dtype=np.float32)[order]) for x in (mean, var))
    ticks, warm = a.years * CR.YEAR, 240
    runner = CR.ScoredRunner(m, bank, len(envs), ticks, obs_normalize=True,
                             execution=CR.default_execution(m.device), diagnostics=True,
                             frame_average=CR.policy_frames(policies, m.dm_ids))
    temperature = torch.tensor(float(getattr(envs[0], "softmax_temperature", 1.0) or 1.0), device=m.device)
    g = m.ids.index(PLANK)
    env = envs[0]
    col = env.global_fg_order.index(PLANK)
    adults = float(env.open_dm_total[PLANK]) * np.asarray(env.open_dm_season[PLANK], dtype=np.float64)
    share = np.asarray(env.stage_start[:, col], dtype=np.float64)
    design_year = adults / (1.0 - share)                     # the design B of every year tick
    with torch.no_grad():
        b, r, h = m.import_state(envs)
        light = m.light_starts(envs)
        j = m.import_juvenile(envs) if m.stages_on else None
        keys = torch.tensor([int(e.current_world_seed) for e in envs], dtype=torch.int64, device=m.device)
        extra = CR.impact_state(m, envs)
        runner.reset(b, r, keys, warm, mean, var, temperature, light_start=light, hidden=h, juvenile=j, **extra)
        runner.run(warm)
        wb, wr, wj = CR.reanchor_worlds(b.to(m.wide).sum(-1), runner.biomass, runner.reserve,
                                        runner.juvenile if m.stages_on else None, (b, r, j),
                                        m.reanchor_mask, m.reanchor_tissue)
        light = torch.remainder(light + warm, m.light_period)
        runner.reset(wb.clone(), wr.clone(), keys, ticks, mean, var, temperature, light_start=light,
                     hidden=runner.hidden.clone(), juvenile=wj.clone() if m.stages_on else None, **extra)
        start = int(light[0])
        assert bool((light == start).all())
        rows = {k: [] for k in ("totals", "juvenile", "reserve", "design")}
        years = {k: [] for k in ("flow", "import", "loss", "diet")}

        def book(tick):
            rows["totals"].append(runner.biomass.to(m.wide).sum(-1).cpu().numpy())
            rows["juvenile"].append(runner.juvenile[:, g].to(m.wide).sum(-1).cpu().numpy())
            rows["reserve"].append(runner.reserve[:, g].to(m.wide).sum(-1).cpu().numpy())
            rows["design"].append(design_year[(start + tick) % len(design_year)])

        book(0)
        for n in range(1, ticks // a.block + 1):
            runner.run(a.block)
            book(n * a.block)
            if (n * a.block) % CR.YEAR == 0:
                years["flow"].append(runner.flow_book.cpu().numpy().copy())       # [E, book, G]
                years["import"].append(runner.import_book.cpu().numpy().copy())   # [E, G]
                years["loss"].append(runner.loss_book.cpu().numpy().copy())       # [E, cause, G]
                years["diet"].append(runner.diet_book[:, :, g].cpu().numpy().copy())  # eaten planktivores [E, G]
    out = {k: np.stack(v, 1) if k != "design" else np.asarray(v) for k, v in rows.items()}
    out.update({"year_" + k: np.stack(v, 1) for k, v in years.items()})
    out.update(ids=np.array(m.ids), worlds=np.array(WORLDS), block=a.block, key=a.key,
               flow_names=np.array([n for n, _ in FLOW_BOOKS]), loss_names=np.array(runner.LOSS_ORDER),
               max_reserve=float(env.fgs[PLANK].max_energy_reserve))
    np.savez_compressed(a.out, **out)
    print(a.out)


if __name__ == "__main__":
    main()

"""Cascade test: fished seals with the planktivores lifted to their design level.

    cascade.py POLICY_DIR OUT.npz [--years 10] [--block 120] [--set first|long]

The inference world of seal_months.py (day 306, 60 d warm-up, today's
climate). Worlds in one batch: (fishing, planktivore outside scale) in
WORLDS. The scale multiplies the planktivores' migration target (section
403, the rollout's ``climate`` outside scale); the start is unchanged.
After every block: every group's total, the seals' fill and share of
tonnes in starving cells. See ../CASCADE_CRITERION.md.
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

DAY, SEED = 306, 12
WORLDS = ((1.0, 1.0), (1.0, 1.4), (1.0, 1.8), (1.0, 2.2), (0.0, 1.0))
# Follow-up batch (CASCADE_CRITERION.md): (fishing, scale, seed).
LONG = tuple((f, k, sd) for sd in (12, 13) for f, k in ((1.0, 1.0), (1.0, 1.5), (0.0, 1.5)))
PLANK = "planktivorous_fish"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies")
    p.add_argument("out")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--block", type=int, default=120)
    p.add_argument("--set", choices=("first", "long"), default="first")
    a = p.parse_args()
    worlds = tuple((f, k, SEED) for f, k in WORLDS) if a.set == "first" else LONG
    with tempfile.TemporaryDirectory() as folder:
        slot, policies, mean, var = CR.load_set(folder, a.policies)
        envs = [CR.build_env(folder, DAY, sd, slot, (60, 60), f) for f, _, sd in worlds]
    m = CR.TensorEcosystem(envs[0], "auto")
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
    if not runner.outside_scale_on:
        raise SystemExit("no outside scale in this model")
    temperature = torch.tensor(float(getattr(envs[0], "softmax_temperature", 1.0) or 1.0), device=m.device)
    outside = torch.ones((len(envs), m.G), device=m.device)
    outside[:, m.ids.index(PLANK)] = torch.tensor([k for _, k, _ in worlds], device=m.device)
    climate = (None, outside)
    s = m.ids.index("seals")
    me = float(envs[0].fgs["seals"].params["max_energy_reserve"])
    u = float(envs[0].fgs["seals"].params["maintenance_level"])
    with torch.no_grad():
        b, r, h = m.import_state(envs)
        light = m.light_starts(envs)
        j = m.import_juvenile(envs) if m.stages_on else None
        keys = torch.tensor([int(e.current_world_seed) for e in envs], dtype=torch.int64, device=m.device)
        extra = CR.impact_state(m, envs)
        runner.reset(b, r, keys, warm, mean, var, temperature, light_start=light, hidden=h, juvenile=j,
                     climate=climate, **extra)
        runner.run(warm)
        wb, wr, wj = CR.reanchor_worlds(b.to(m.wide).sum(-1), runner.biomass, runner.reserve,
                                        runner.juvenile if m.stages_on else None, (b, r, j),
                                        m.reanchor_mask, m.reanchor_tissue)
        light = torch.remainder(light + warm, m.light_period)
        runner.reset(wb.clone(), wr.clone(), keys, ticks, mean, var, temperature, light_start=light,
                     hidden=runner.hidden.clone(), juvenile=wj.clone() if m.stages_on else None,
                     climate=climate, **extra)
        rows = {k: [] for k in ("totals", "fill", "starving")}

        def book():
            B, R = runner.biomass.to(m.wide), runner.reserve.to(m.wide)
            bs = B[:, s]
            fill_cell = R[:, s] / (bs * me).clamp_min(1e-12)
            rows["totals"].append(B.sum(-1).cpu().numpy())
            rows["fill"].append((R[:, s].sum(-1) / (bs.sum(-1) * me).clamp_min(1e-12)).cpu().numpy())
            rows["starving"].append(((bs * (fill_cell < u + 0.02)).sum(-1)
                                     / bs.sum(-1).clamp_min(1e-12)).cpu().numpy())

        book()
        for _ in range(ticks // a.block):
            runner.run(a.block)
            book()
    out = {k: np.stack(v, 1) for k, v in rows.items()}          # [world, block + 1, ...]
    out.update(ids=np.array(m.ids), worlds=np.array(worlds), block=a.block, u=u)
    np.savez_compressed(a.out, **out)
    print(a.out)


if __name__ == "__main__":
    main()

"""Seals under today's fishing and unfished, month by month (30-day blocks).

    seal_months.py POLICY_DIR OUT.npz [--years 10] [--block 120]

The inference world of the warming runs (day 306, 60 d warm-up, currents on,
today's climate), fished and unfished in one batch. After every block: the
seals' diet and losses in it (differences of the cumulative books), their
total, biomass-weighted reserve fill and share of tonnes in starving cells,
action shares (cell means, as the runner keeps them), and the prey density
the seals stand on (seal-weighted) against the box mean.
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
PREY = ("benthivorous_fish", "whiting", "predatory_fish", "planktivorous_fish")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("policies")
    p.add_argument("out")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--block", type=int, default=120)
    a = p.parse_args()
    fishing = (1.0, 0.0)
    with tempfile.TemporaryDirectory() as folder:
        slot, policies, mean, var = CR.load_set(folder, a.policies)
        envs = [CR.build_env(folder, DAY, SEED, slot, (60, 60), f) for f in fishing]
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
    temperature = torch.tensor(float(getattr(envs[0], "softmax_temperature", 1.0) or 1.0), device=m.device)
    s, ds = m.ids.index("seals"), list(m.dm_ids).index("seals")
    prey = [m.ids.index(g) for g in PREY]
    me = float(envs[0].fgs["seals"].params["max_energy_reserve"])
    u = float(envs[0].fgs["seals"].params["maintenance_level"])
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
        rows = {k: [] for k in ("diet", "loss", "seals", "fill", "starving", "actions", "prey_at_seals",
                                "prey_box", "totals")}
        last = {"diet": runner.diet_book[:, s].clone(), "loss": runner.loss_book[:, :, s].clone(),
                "act": runner.action_sum[:, ds].clone(), "n": runner.active_ticks[:, ds].clone()}
        for _ in range(ticks // a.block):
            runner.run(a.block)
            diet, loss = runner.diet_book[:, s], runner.loss_book[:, :, s]
            act, n = runner.action_sum[:, ds], runner.active_ticks[:, ds]
            rows["diet"].append((diet - last["diet"]).cpu().numpy())
            rows["loss"].append((loss - last["loss"]).cpu().numpy())
            rows["actions"].append(((act - last["act"]) / (n - last["n"]).clamp_min(1)[:, None]).cpu().numpy())
            last = {"diet": diet.clone(), "loss": loss.clone(), "act": act.clone(), "n": n.clone()}
            B, R = runner.biomass.to(m.wide), runner.reserve.to(m.wide)
            bs = B[:, s]
            fill_cell = R[:, s] / (bs * me).clamp_min(1e-12)
            rows["seals"].append(bs.sum(-1).cpu().numpy())
            rows["fill"].append((R[:, s].sum(-1) / (bs.sum(-1) * me).clamp_min(1e-12)).cpu().numpy())
            rows["starving"].append(((bs * (fill_cell < u + 0.02)).sum(-1) / bs.sum(-1).clamp_min(1e-12)).cpu().numpy())
            w = bs / bs.sum(-1, keepdim=True).clamp_min(1e-12)
            rows["prey_at_seals"].append(torch.stack([(B[:, g] * w).sum(-1) for g in prey], -1).cpu().numpy())
            rows["prey_box"].append(torch.stack([B[:, g].mean(-1) for g in prey], -1).cpu().numpy())
            rows["totals"].append(B.sum(-1).cpu().numpy())
    out = {k: np.stack(v, 1) for k, v in rows.items()}          # [world, block, ...]
    out.update(ids=np.array(m.ids), prey=np.array(PREY), loss_order=np.array(runner.LOSS_ORDER),
               fishing=np.array(fishing), block=a.block, u=u,
               energy=np.array([float(envs[0].fgs[g].params.get("energy_content", 0)) for g in m.ids]))
    np.savez_compressed(a.out, **out)
    print(a.out)


if __name__ == "__main__":
    main()

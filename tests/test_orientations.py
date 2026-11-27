"""Section 311: random D4 frames of the GPU training worlds' policies (lib/gpu/orientation.py)."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lib.gpu import orientation as orient


def _trainer(orientations="dihedral", worlds=2, warmup=0):
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    torch.set_num_threads(1)
    spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12)))
    return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=7,
                            worlds=worlds, warmup_ticks=warmup, orientations=orientations)


def test_group_algebra():
    for g in range(8):
        assert sorted(orient.direction_map(g)) == [0, 1, 2, 3]
        assert orient.compose(g, orient.compose(0, 0)) == g
        inv = orient.inverse(g)
        assert [orient.direction_map(g)[inv[w]] for w in range(4)] == [0, 1, 2, 3]
    r1 = 1
    assert orient.compose(r1, orient.compose(r1, orient.compose(r1, r1))) == 0
    for f in range(4, 8):
        assert orient.compose(f, f) == 0
    table = {(a, b): orient.compose(a, b) for a in range(8) for b in range(8)}
    assert set(table.values()) == set(range(8))
    assert orient.direction_map(4) == [0, 3, 2, 1]      # east-west mirror
    assert orient.direction_map(6) == [2, 1, 0, 3]      # north-south mirror


def test_schedule_meets_every_frame_equally():
    seen = [orient.schedule(7, e, 1)[0] for e in range(16)]
    assert sorted(seen[:8]) == list(range(8)) and sorted(seen[8:]) == list(range(8))
    two = [g for e in range(4) for g in orient.schedule(7, e, 2)]
    assert sorted(two) == list(range(8))
    assert orient.schedule(7, 3, 1) == orient.schedule(7, 3, 1)
    flips = {orient.schedule(1, e, 1, "flips")[0] for e in range(4)}
    assert flips == set(orient.GROUPS["flips"])


def test_feature_tables_permute_neighbour_slots_only():
    t = _trainer("none")
    m = t.model
    tables = orient.feature_tables(m)
    assert tables.shape == (8, m.D, m.F)
    assert torch.equal(tables[0], torch.arange(m.F).expand(m.D, -1))
    slots = orient.neighbour_slots(m)
    for d in range(m.D):
        neighbour = {f for four in slots[d].values() for f in four}
        assert len(neighbour) == 4 * len(slots[d]) and len(slots[d]) > 0
        for g in range(8):
            row = tables[g, d].tolist()
            assert sorted(row) == list(range(m.F))
            assert all(row[f] == f for f in range(m.F) if f not in neighbour)
    # The east-west mirror swaps every channel's E and W slots.
    for d in range(m.D):
        for four in slots[d].values():
            assert tables[4, d, four[1]] == four[3] and tables[4, d, four[3]] == four[1]
            assert tables[4, d, four[0]] == four[0] and tables[4, d, four[2]] == four[2]


def _start(t):
    m = t.model
    t.refresh_worlds()
    keys = torch.arange(t.worlds, dtype=torch.int64) + 5
    b = t.world_biomass.clone()
    r = m.initial_nutrients(t.spawner.reserves(b, keys, t.world_light_start), t.world_light_start)
    return b, r, keys


def _run(t, weights_bank, orientations, orientation, ticks=3):
    from lib.gpu.rollout import RolloutRunner
    m = t.model
    runner = RolloutRunner(m, weights_bank, 1, t.worlds, execution="eager", orientations=orientations)
    runner.set_weights(weights_bank.pack([w[None] for w in weights_bank.flat_weights()]))
    b, r, keys = _start(t)
    mean = torch.zeros((m.D, m.F)); var = torch.ones((m.D, m.F))
    runner.reset(b, r, keys, ticks, mean, var, torch.tensor(1.0), light_start=t.world_light_start,
                 orientation=orientation)
    runner.run(ticks)
    return runner.biomass.clone(), runner.action_sum.clone()


def test_identity_frame_is_bitwise_unchanged():
    t = _trainer("none")
    plain = _run(t, t.bank, False, None)
    framed = _run(t, t.bank, True, torch.zeros(t.worlds, dtype=torch.long))
    assert torch.equal(plain[0], framed[0]) and torch.equal(plain[1], framed[1])


@pytest.mark.parametrize("g", [1, 4, 6, 7])
def test_runtime_frame_equals_transformed_weights(g):
    """The runtime gather of inputs and move logits gives the same rollout as
    an identity runner whose policies carry the transform in their weights
    (first-layer columns, last-layer move rows), as in the mirror probe."""
    t = _trainer("none")
    m = t.model
    tables = orient.feature_tables(m)
    inv = orient.inverse(g)
    bank = copy.deepcopy(t.bank)
    with torch.no_grad():
        for d, fid in enumerate(m.dm_ids):
            lin = [x for x in bank.policies[fid].net if isinstance(x, torch.nn.Linear)]
            n = lin[0].in_features
            w1 = lin[0].weight.clone()
            new = torch.zeros_like(w1)
            for f in range(n):
                new[:, int(tables[g, d, f])] += w1[:, f]
            lin[0].weight.copy_(new)
            wl, bl = lin[-1].weight[:4].clone(), lin[-1].bias[:4].clone()
            for w in range(4):
                lin[-1].weight[w] = wl[inv[w]]
                lin[-1].bias[w] = bl[inv[w]]
    framed = _run(t, t.bank, True, torch.full((t.worlds,), g, dtype=torch.long))
    weighted = _run(t, bank, False, None)
    torch.testing.assert_close(framed[0], weighted[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(framed[1], weighted[1], rtol=1e-4, atol=1e-4)
    plain = _run(t, t.bank, False, None)
    assert not torch.allclose(plain[1], framed[1])


def test_closed_edges_stay_closed_in_every_frame():
    t = _trainer("none")
    m = t.model
    b, r, keys = _start(t)
    logits = torch.randn((t.worlds, m.D, m.C, m.A))
    moves = orient.move_tables("cpu")
    for g in range(8):
        perm = moves[g][None].expand(t.worlds, -1)
        mv = torch.gather(logits[..., :4], 3, perm[:, None, None, :].expand(-1, m.D, m.C, -1))
        probs = m.action_probabilities(torch.cat((mv, logits[..., 4:]), 3), b, torch.tensor(1.0))
        blocked = ~((m.dm_move_mask[None] > 0) & m.can_move)          # [1, D, 4, C]
        moves_p = probs[:, :, :4]                                        # [E, D, 4, C]
        assert bool(blocked.any())
        assert float(moves_p[blocked.expand_as(moves_p)].abs().max()) < 1e-30


def test_trainer_shares_the_frame_and_logs_it():
    t = _trainer("dihedral", worlds=2, warmup=4)
    t.train_step(n_eval_ticks=2)
    got = t.metrics()["orientations"]
    assert len(got) == 2 and all(0 <= g <= 7 for g in got)
    want = torch.as_tensor(orient.schedule(t.seed_value, t.iterations_completed - 1 + 0, 2))
    expected = orient.move_tables("cpu")[t.world_orientation]
    assert torch.equal(t.warm_runner.move_perm, expected)
    per = expected[None].expand(t.runner.E // t.worlds, -1, -1).reshape(t.runner.E, 4)
    assert torch.equal(t.runner.move_perm, per)
    assert want.numel() == 2


def test_none_has_no_orientation_metrics_and_cli():
    from lib.gpu.cli import trainer_options
    from train_gpu import build_parser
    t = _trainer("none", worlds=1)
    t.train_step(n_eval_ticks=2)
    assert "orientations" not in t.metrics()
    assert not t.runner.orientations
    parser = build_parser()
    assert trainer_options(parser.parse_args(["--project", "mareld2.yaml"]))["orientations"] == "none"
    opts = trainer_options(parser.parse_args(["--project", "mareld2.yaml", "--orientations", "dihedral"]))
    assert opts["orientations"] == "dihedral"
    with pytest.raises(ValueError):
        _trainer("all")


def test_transform_policies_matches_runtime_frame():
    """The probe's weight transform (orientation.transform_policies) is the
    runtime frame's equivalent."""
    t = _trainer("none")
    m = t.model
    g = 5
    pols, _mean, _var = orient.transform_policies(t.bank.policies, None, None, m, g)
    bank = copy.deepcopy(t.bank)
    bank.install([torch.cat([p.detach().reshape(-1) for p in pols[f].parameters()])
                  for f in m.dm_ids])
    framed = _run(t, t.bank, True, torch.full((t.worlds,), g, dtype=torch.long))
    weighted = _run(t, bank, False, None)
    torch.testing.assert_close(framed[0], weighted[0], rtol=1e-4, atol=1e-4)
    mean = np.arange(m.D * m.F, dtype=np.float64).reshape(m.D, m.F)
    _p, m2, v2 = orient.transform_policies(t.bank.policies, mean, mean + 1, m, g)
    tables = orient.feature_tables(m).numpy()[g]
    for d in range(m.D):
        n = m.in_dims[d]
        np.testing.assert_array_equal(m2[d, tables[d][:n]], mean[d, :n])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA GPU required")
def test_cuda_graph_runner_switches_frames_between_resets():
    """Captured CUDA graphs read the frame from in-place buffers: one runner
    reset with two different frames reproduces each frame's
    weight-transformed twin (a stale frame would train in one orientation)."""
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.rollout import RolloutRunner
    from lib.gpu.trainer import TensorARSTrainer
    spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12)))
    t = TensorARSTrainer(spec, device="cuda", execution="cuda-graph", n_deltas=2, hidden_dim=7,
                         worlds=2, orientations="none")
    m = t.model
    t.refresh_worlds()
    keys = torch.arange(t.worlds, dtype=torch.int64, device=m.device) + 5
    b0 = t.world_biomass.clone()
    r0 = m.initial_nutrients(t.spawner.reserves(b0, keys, t.world_light_start), t.world_light_start)
    mean = torch.zeros((m.D, m.F), device=m.device)
    var = torch.ones((m.D, m.F), device=m.device)

    def run(runner, bank, frame, ticks=8):
        runner.set_weights(bank.pack([w[None] for w in bank.flat_weights()]))
        runner.reset(b0, r0, keys, ticks, mean, var, torch.tensor(1.0, device=m.device),
                     light_start=t.world_light_start, orientation=frame)
        runner.run(ticks)
        return runner.biomass.clone()

    framed = RolloutRunner(m, t.bank, 1, t.worlds, execution="cuda-graph", graph_ticks=4,
                           orientations=True)
    plain = RolloutRunner(m, t.bank, 1, t.worlds, execution="cuda-graph", graph_ticks=4)
    for g in (6, 1, 6):
        got = run(framed, t.bank, torch.full((t.worlds,), g, dtype=torch.long, device=m.device))
        pols, _m, _v = orient.transform_policies(t.bank.policies, None, None, m, g)
        bank = copy.deepcopy(t.bank)
        bank.install([torch.cat([p.detach().reshape(-1) for p in pols[f].parameters()])
                      for f in m.dm_ids])
        want = run(plain, bank, None)
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    framed.close()
    plain.close()

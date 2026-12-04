"""Section 312: frame-averaged policies (train_gpu.py --frame-average none|8|4).

Also the D4 utilities of lib/gpu/orientation.py that section 311's random
training-world orientations used (the flag itself is gone).
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.gpu import orientation as orient  # noqa: E402


def _trainer(frame_average=1, worlds=1, warmup=0, hidden=7):
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    torch.set_num_threads(1)
    spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12)))
    return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=hidden,
                            worlds=worlds, warmup_ticks=warmup, frame_average=frame_average)


def _runner(t, n):
    from lib.gpu.rollout import RolloutRunner
    runner = RolloutRunner(t.model, t.bank, 1, t.worlds, execution="eager", frame_average=n)
    runner.set_weights(t.bank.pack([w[None] for w in t.bank.flat_weights()]))
    return runner


def _start(t):
    m = t.model
    t.refresh_worlds()
    keys = torch.arange(t.worlds, dtype=torch.int64) + 5
    b = t.world_biomass.clone()
    r = m.initial_nutrients(t.spawner.reserves(b, keys, t.world_light_start), t.world_light_start)
    return b, r, keys


# ---------------------------------------------------------------- D4 utilities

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
    # The four-frame set is the rotation subgroup: closed under composition.
    rot = orient.FRAME_SETS[4]
    assert {orient.compose(a, b) for a in rot for b in rot} == set(rot)


def test_frame_count_parses_the_flag_values():
    assert orient.frame_count("none") == orient.frame_count(None) == orient.frame_count(1) == 1
    assert orient.frame_count("8") == orient.frame_count(8) == 8
    assert orient.frame_count("4") == 4
    with pytest.raises(ValueError):
        orient.frame_count("dihedral")
    with pytest.raises(ValueError):
        orient.frame_count(2)


def test_feature_tables_permute_neighbour_slots_only():
    t = _trainer()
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
    for d in range(m.D):
        for four in slots[d].values():
            assert tables[4, d, four[1]] == four[3] and tables[4, d, four[3]] == four[1]
            assert tables[4, d, four[0]] == four[0] and tables[4, d, four[2]] == four[2]


def _quads_gpu(model):
    return [sorted(list(q) for q in chans.values()) for chans in orient.neighbour_slots(model)]


def test_direction_slots_match_the_tensor_engine_on_the_project():
    """The reference env's slot layout (orientation.direction_slots, CPU)
    equals the tensor engine's offsets (neighbour_slots) on mareld2.yaml:
    juveniles, daylight, the set-point room and the bed depth all on."""
    t = _trainer()
    env = t.spec.env
    assert any(env.dm_depth_obs) and getattr(env, "_has_daylight", False)
    cpu = [sorted(q) for q in orient.direction_slots(env)]
    assert cpu == _quads_gpu(t.model)


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("daylight", [False, True])
def test_direction_slots_match_on_fixtures(depth, daylight):
    from lib.gpu.ecosystem import TensorEcosystem
    from test_gpu_ecosystem import make_env
    from test_depth_observation import _with_depth
    kw = {}
    if daylight:
        kw["daylight"] = {"latitude_deg": 58.15, "tick_hours": 6, "start_tick": 400,
                          "random_start": False}
    env = make_env(migration=True, min_split=0.0, extinction_factor=0.0, shape=(5, 5), **kw)
    if depth:
        _with_depth(env, observers=["a"])
    model = TensorEcosystem(env, "cpu")
    assert [sorted(q) for q in orient.direction_slots(env)] == _quads_gpu(model)


def test_pool_stats_is_the_pooled_sample_statistics():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 4)) * np.array([1.0, 2.0, 0.5, 3.0]) + np.array([0.0, 1.0, -2.0, 5.0])
    mean = np.concatenate([x.mean(0), [7.0]])[None]
    var = np.concatenate([x.var(0), [2.0]])[None]
    m, v = orient.pool_stats(mean, var, [[[0, 1, 2, 3]]])
    np.testing.assert_allclose(m[0, :4], x.mean(), rtol=1e-12)
    np.testing.assert_allclose(v[0, :4], x.var(), rtol=1e-12)
    assert m[0, 4] == 7.0 and v[0, 4] == 2.0
    P = orient.pool_matrix([[[0, 1, 2, 3]]], 5)
    s = np.arange(5.0)[None]
    np.testing.assert_allclose(np.einsum("df,dfg->dg", s, P), [[1.5, 1.5, 1.5, 1.5, 4.0]])


# ---------------------------------------------------------------- the averaged policy

def test_folded_first_layer_equals_separate_passes():
    """One matmul with the folded first layer gives every frame's logits of
    the policy on its rotated or mirrored observations."""
    t = _trainer()
    m = t.model
    weights, biases = t.bank.pack([w[None] for w in t.bank.flat_weights()])
    obs = torch.randn((1, m.D, 2 * m.C, m.F))
    tables = orient.feature_tables(m)
    for n in (8, 4):
        frames = list(orient.FRAME_SETS[n])
        fold = torch.as_tensor(orient.fold_tables(tables.numpy()[frames]), dtype=torch.long)
        folded = t.bank.fold_first_layer(weights[0], fold)
        got = t.bank.forward_frames(obs, folded, weights, biases, n)
        for i, g in enumerate(frames):
            seen = torch.gather(obs, 3, tables[g][None, :, None, :].expand_as(obs))
            want = t.bank.forward(seen, weights, biases)
            torch.testing.assert_close(got[:, :, i], want, rtol=1e-5, atol=1e-5)


def _averaged(runner, obs, b):
    return runner.frame_probabilities(obs, b, torch.tensor(1.0))


@pytest.mark.parametrize("n", [8, 4])
def test_averaged_policy_is_equivariant(n):
    """A(T_h o)[w] = A(o)[h(w)] for every frame h of the set, in every cell
    off the closed edges (where the world's move mask breaks the symmetry);
    rest and the eat shares are invariant. With 4 frames only the
    rotations hold."""
    t = _trainer(hidden=11)
    m = t.model
    runner = _runner(t, n)
    b, _r, _k = _start(t)
    obs = torch.randn((1, m.D, m.C, m.F))
    tables = orient.feature_tables(m)
    base = _averaged(runner, obs, b)                       # [1, D, A, C]
    inner = torch.zeros((m.H, m.W), dtype=torch.bool)
    inner[1:-1, 1:-1] = True
    inner = inner.reshape(-1)
    # A DM whose move mask is fixed to the world inside the grid too (section
    # 349's descend-only bed classes follow the depth map, not the frame) is
    # left out: the symmetry is the policy's, the mask is the world's.
    free = (m.dm_move_mask[:, :, inner] > 0).all(dim=(1, 2))
    assert free.any()
    for h in orient.FRAME_SETS[n]:
        turned = torch.gather(obs, 3, tables[h][None, :, None, :].expand_as(obs))
        got = _averaged(runner, turned, b)[:, free]
        gmap = orient.direction_map(h)
        want_moves = base[:, free][:, :, gmap][..., inner]
        torch.testing.assert_close(got[:, :, :4][..., inner], want_moves, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(got[:, :, 4:][..., inner], base[:, free][:, :, 4:][..., inner],
                                   rtol=1e-5, atol=1e-6)
    if n == 4:
        mirror = torch.gather(obs, 3, tables[4][None, :, None, :].expand_as(obs))
        got = _averaged(runner, mirror, b)[:, free]
        assert not torch.allclose(got[:, :, :4][..., inner],
                                  base[:, free][:, :, orient.direction_map(4)][..., inner], atol=1e-4)


def test_averaged_moves_stay_masked():
    t = _trainer()
    m = t.model
    runner = _runner(t, 8)
    b, _r, _k = _start(t)
    probs = _averaged(runner, torch.randn((1, m.D, m.C, m.F)), b)
    blocked = ~((m.dm_move_mask[None] > 0) & m.can_move)
    moves = probs[:, :, :4]
    assert bool(blocked.any())
    assert float(moves[blocked.expand_as(moves)].abs().max()) < 1e-30
    torch.testing.assert_close(probs.sum(2), torch.ones_like(probs.sum(2)))


def test_transformed_weights_leave_the_averaged_policy_unchanged():
    """orientation.transform_policies puts a frame in the weights; averaged
    over the eight frames the policy is the same (the orientation probe of a
    frame-averaged checkpoint has no spread), with symmetric statistics."""
    t = _trainer(hidden=9)
    m = t.model
    b, _r, _k = _start(t)
    obs = torch.randn((1, m.D, m.C, m.F))
    base = _averaged(_runner(t, 8), obs, b)
    pols, _mean, _var = orient.transform_policies(t.bank.policies, None, None, m, 5)
    twin = copy.deepcopy(t)
    twin.bank.install([torch.cat([p.detach().reshape(-1) for p in pols[f].parameters()])
                       for f in m.dm_ids])
    got = _averaged(_runner(twin, 8), obs, b)
    torch.testing.assert_close(got, base, rtol=1e-5, atol=1e-6)


def test_rollout_pools_the_statistics():
    t = _trainer()
    m = t.model
    runner = _runner(t, 8)
    b, r, keys = _start(t)
    mean = torch.randn((m.D, m.F)); var = torch.rand((m.D, m.F)) + 0.5
    runner.reset(b, r, keys, 2, mean, var, torch.tensor(1.0), light_start=t.world_light_start)
    for d, chans in enumerate(orient.neighbour_slots(m)):
        for four in chans.values():
            assert torch.allclose(runner.obs_mean[d, four], runner.obs_mean[d, four[0]])
            assert torch.allclose(runner.obs_var[d, four], runner.obs_var[d, four[0]])
    runner.run(2)
    assert torch.isfinite(runner.biomass).all()


def test_cpu_equals_tensor_engine_averaged():
    """The reference engine's averaged decisions (policies.frame_logits) equal
    the tensor engine's (RolloutRunner.frame_probabilities) on one state."""
    from lib.gpu.ecosystem import TensorEcosystem
    from lib.gpu.policy import PolicyBank
    from lib.gpu.rollout import RolloutRunner
    from test_gpu_ecosystem import make_env, manual_actions
    from test_depth_observation import _with_depth
    env = make_env(migration=True, min_split=0.0, extinction_factor=0.0, shape=(5, 5),
                   daylight={"latitude_deg": 58.15, "tick_hours": 6, "start_tick": 400,
                             "random_start": False})
    _with_depth(env, observers=["a"])
    model = TensorEcosystem(env, "cpu")
    bank = PolicyBank(model, hidden_dim=9, hidden_layers=2, seed=13)
    for p in bank.policies.values():
        p.frame_average = 8
    env.policies = {f: copy.deepcopy(p).cpu() for f, p in bank.policies.items()}
    env.build_static_caches()
    env.rebuild_batched_weights()
    assert env._frames is not None and env._frames["n"] == 8
    b, r, hidden = model.import_state([env])
    runner = RolloutRunner(model, bank, 1, 1, execution="eager", frame_average=8)
    light = model.light_index(model.light_starts([env]), torch.tensor(0))
    obs = model.observations(b, r, hidden, light, None, None, tick=torch.tensor(0))
    probs = runner.frame_probabilities(obs, b, model.tensor(1.0))
    ours = manual_actions(probs, env)
    cpu = env.policy_controller.forward(env.get_observation())
    for field in ("move", "rest", "eat"):
        np.testing.assert_allclose(getattr(ours, field), getattr(cpu, field), atol=2e-6, rtol=2e-5)


def test_cpu_refuses_an_averaged_policy_without_the_batched_path():
    from test_gpu_ecosystem import make_env
    from lib.gpu.policy import PolicyBank
    from lib.gpu.ecosystem import TensorEcosystem
    env = make_env(migration=True, min_split=0.0, extinction_factor=0.0, shape=(5, 5))
    model = TensorEcosystem(env, "cpu")
    bank = PolicyBank(model, hidden_dim=9, hidden_layers=2, seed=13)
    env.policies = {f: copy.deepcopy(p).cpu() for f, p in bank.policies.items()}
    for p in env.policies.values():
        p.frame_average = 8
    env.build_static_caches()
    env._batched_ready = False
    env._frames = None
    with pytest.raises(RuntimeError):
        env.policy_controller.forward(env.get_observation())


# ---------------------------------------------------------------- trainer and checkpoints

def test_trainer_keeps_the_statistics_symmetric_and_flags_the_policies():
    t = _trainer(8, warmup=3)
    t.train_step(n_eval_ticks=3)
    for d, chans in enumerate(orient.neighbour_slots(t.model)):
        for four in chans.values():
            assert torch.allclose(t.obs_mean[d, four], t.obs_mean[d, four[0]])
            assert torch.allclose(t.obs_var[d, four], t.obs_var[d, four[0]])
    assert all(p.frame_average == 8 for p in t.bank.policies.values())
    assert t.runner.n_frames == 8 and t.warm_runner.n_frames == 8
    assert "orientations" not in t.metrics()


def test_none_allocates_nothing_and_is_the_default():
    t = _trainer()
    assert t.frame_average == 1 and t.runner.n_frames == 1
    assert not hasattr(t.runner, "folded")
    from lib.gpu.cli import trainer_options
    from train_gpu import build_parser
    parser = build_parser()
    assert trainer_options(parser.parse_args(["--project", "mareld2.yaml"]))["frame_average"] == "none"
    for value in ("8", "4"):
        opts = trainer_options(parser.parse_args(["--project", "mareld2.yaml", "--frame-average", value]))
        assert opts["frame_average"] == value
    with pytest.raises(SystemExit):
        parser.parse_args(["--project", "mareld2.yaml", "--orientations", "dihedral"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--project", "mareld2.yaml", "--frame-average", "dihedral"])


def test_checkpoints_carry_the_frame_average(tmp_path):
    import inference
    t = _trainer(8)
    t.export_policies(tmp_path / "avg")
    payload = torch.load(tmp_path / "avg" / f"policy_{t.model.dm_ids[0]}.pth", weights_only=False)
    assert payload["frame_average"] == 8
    env = t.spec.env
    pols, _m, _v = inference.load_policies_and_stats(env, str(tmp_path / "avg"), verbose=False)
    assert {p.frame_average for p in pols.values()} == {8}
    # A trainer checkpoint resumes only with the same frame average.
    state = t.state_dict()
    assert state["frame_average"] == 8
    plain = _trainer(1)
    with pytest.raises(ValueError, match="frame-average"):
        plain.load_state_dict(state)
    old = dict(plain.state_dict())
    old.pop("frame_average")
    _trainer(1).load_state_dict(old)              # checkpoints before 312 = none
    with pytest.raises(ValueError, match="frame-average"):
        _trainer(8).load_state_dict(old)


def test_warm_start_from_unaveraged_policies_pools_their_statistics(tmp_path):
    t = _trainer(1)
    with torch.no_grad():
        t.obs_mean.copy_(torch.randn_like(t.obs_mean))
        t.obs_var.copy_(torch.rand_like(t.obs_var) + 0.5)
        t.obs_count.fill_(10)
    t.export_policies(tmp_path / "plain")
    avg = _trainer(8)
    avg.import_policies(tmp_path / "plain")
    quads = [[list(q) for q in chans.values()] for chans in orient.neighbour_slots(avg.model)]
    # The policy files store float32 statistics.
    want_m, want_v = orient.pool_stats(t.obs_mean.numpy().astype(np.float32),
                                       t.obs_var.numpy().astype(np.float32), quads)
    np.testing.assert_allclose(avg.obs_mean.numpy(), want_m, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(avg.obs_var.numpy(), want_v, rtol=1e-6, atol=1e-7)
    assert all(p.frame_average == 8 for p in avg.bank.policies.values())


def test_inference_refuses_mixed_frame_averages(tmp_path):
    import inference
    t = _trainer(8)
    t.export_policies(tmp_path / "mix")
    path = tmp_path / "mix" / f"policy_{t.model.dm_ids[0]}.pth"
    payload = torch.load(path, weights_only=False)
    payload["frame_average"] = 1
    torch.save(payload, path)
    with pytest.raises(inference.PolicyCheckpointMismatchError):
        inference.load_policies_and_stats(t.spec.env, str(tmp_path / "mix"), verbose=False)


def test_gpu_inference_runner_reads_the_flag(tmp_path):
    import inference
    from lib.gpu.inference import build_runner
    t = _trainer(4)
    t.export_policies(tmp_path / "rot")
    env = t.spec.env
    pols, mean, var = inference.load_policies_and_stats(env, str(tmp_path / "rot"), verbose=False)
    model, runner = build_runner(env, pols, mean, var, 3, device="cpu", execution="eager")
    assert runner.n_frames == 4
    runner.run(3)
    assert torch.isfinite(runner.biomass).all()
    runner.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA GPU required")
def test_cuda_graph_refolds_after_new_weights():
    """A captured graph reads the folded first layer in place: new weights
    between two runs reach the averaged decisions."""
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.rollout import RolloutRunner
    from lib.gpu.trainer import TensorARSTrainer
    spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12)))
    t = TensorARSTrainer(spec, device="cuda", execution="cuda-graph", n_deltas=2, hidden_dim=7,
                         worlds=1, frame_average=8)
    m = t.model
    t.refresh_worlds()
    keys = torch.arange(1, dtype=torch.int64, device=m.device) + 5
    b0 = t.world_biomass.clone()
    r0 = m.initial_nutrients(t.spawner.reserves(b0, keys, t.world_light_start), t.world_light_start)
    mean = torch.zeros((m.D, m.F), device=m.device)
    var = torch.ones((m.D, m.F), device=m.device)

    def run(runner, flat, ticks=8):
        runner.set_weights(t.bank.pack([w[None] for w in flat]))
        runner.reset(b0, r0, keys, ticks, mean, var, torch.tensor(1.0, device=m.device),
                     light_start=t.world_light_start)
        runner.run(ticks)
        return runner.biomass.clone()

    graph = RolloutRunner(m, t.bank, 1, 1, execution="cuda-graph", graph_ticks=4, frame_average=8)
    eager = RolloutRunner(m, t.bank, 1, 1, execution="eager", frame_average=8)
    other = [w + 0.3 * torch.randn_like(w) for w in t.theta]
    for flat in (t.theta, other, t.theta):
        torch.testing.assert_close(run(graph, flat), run(eager, flat), rtol=1e-3, atol=1e-3)
    graph.close()
    eager.close()

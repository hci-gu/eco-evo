"""Section 308.11: box-wide drawdown of the benthic prey in the GPU training
worlds (train_gpu --depleted-beds)."""
import pytest

torch = pytest.importorskip("torch")


def _trainer(beds, patches=0.0, edge=0.0, worlds=16, warmup=0):
    from lib.gpu.config import EnvironmentBuilder, ProjectSpec
    from lib.gpu.trainer import TensorARSTrainer
    torch.set_num_threads(1)
    spec = ProjectSpec(EnvironmentBuilder(project_path="mareld2.yaml", grid=(12, 12),
                                          migration=True))
    return TensorARSTrainer(spec, device="cpu", execution="eager", n_deltas=2, hidden_dim=7,
                            worlds=worlds, depleted_patches=patches, edge_starts=edge,
                            depleted_beds=beds, warmup_ticks=warmup, spawn_mix=0.0)


def test_share_zero_changes_nothing():
    a, b = _trainer(0.0, patches=0.5, edge=0.5), _trainer(0.0, patches=0.5, edge=0.5)
    a.refresh_worlds(epoch=2)
    b.refresh_worlds(epoch=2)
    torch.testing.assert_close(a.world_depletion, b.world_depletion, rtol=0, atol=0)
    assert not _trainer(0.0).depletes
    assert (a.bed_levels == 1.0).all()


def test_drawn_worlds_have_one_level_in_range_over_every_cell():
    t = _trainer(0.5, worlds=64)
    assert t.depletes
    t.refresh_worlds()
    f = t.world_depletion[:, 0]
    levels = t.bed_levels
    on = levels < 1.0
    assert on.any() and (~on).any()
    assert float(levels[on].min()) >= 0.4 - 1e-6 and float(levels[on].max()) <= 0.8 + 1e-6
    # One level per world, the same in every cell.
    torch.testing.assert_close(f, levels[:, None].expand_as(f))


def test_combines_multiplicatively_with_patches_and_edge_bands():
    both = _trainer(1.0, patches=0.5, edge=0.5)
    alone = _trainer(0.0, patches=0.5, edge=0.5)
    both.refresh_worlds(epoch=4)
    alone.refresh_worlds(epoch=4)
    torch.testing.assert_close(both.world_depletion,
                               alone.world_depletion * both.bed_levels[:, None, None])
    # The start fields themselves are unchanged; the factor acts at reset.
    torch.testing.assert_close(both.world_biomass, alone.world_biomass, rtol=0, atol=0)


def test_only_benthic_groups_lose_tonnes():
    t = _trainer(1.0)
    t.refresh_worlds()
    m = t.model
    keys = torch.zeros(t.worlds, dtype=torch.int64)
    b = t.world_biomass
    r = t.spawner.reserves(b, keys)
    nb, _ = m.deplete(b, r, t.world_depletion)
    for j in range(m.G):
        if bool(m.benthic_mask[0, j, 0]):
            assert float(nb[:, j].sum()) < float(b[:, j].sum())
        else:
            torch.testing.assert_close(nb[:, j], b[:, j])


def test_bad_share_and_levels_refused():
    with pytest.raises(ValueError):
        _trainer(1.5)
    t = _trainer(0.0)
    with pytest.raises(ValueError):
        t.spawner.bed_drawdown(torch.zeros(2, dtype=torch.int64), 0.5, level=(0.0, 0.5))


@pytest.mark.parametrize("warmup", [0, 3])
def test_train_step_logs_the_levels(warmup):
    t = _trainer(0.5, worlds=2, warmup=warmup)
    t.train_step(n_eval_ticks=3)
    levels = t.metrics()["bed_levels"]
    assert len(levels) == 2 and all(0.4 - 1e-6 <= v <= 1.0 for v in levels)


def test_cli_flag_reaches_the_trainer():
    from lib.gpu.cli import trainer_options
    from train_gpu import build_parser
    parser = build_parser()
    assert trainer_options(parser.parse_args(["--project", "mareld2.yaml"]))["depleted_beds"] == 0.0
    args = parser.parse_args(["--project", "mareld2.yaml", "--depleted-beds", "0.25"])
    assert trainer_options(args)["depleted_beds"] == 0.25

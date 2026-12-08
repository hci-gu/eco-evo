"""Section 375: site values live on the project's group entry, biology in
the library (lib/config/site_parameters.py).

The repository library carries no site value; the loader lays the
manifest's over the library, so the groups are built exactly as when the
values sat in the library; a value on the project entry wins over an older
library variant that still carries one; stage biology on a project entry
is refused; the FG editor's Apply helpers move the values in place.
"""
import os

import pytest

from lib.config import site_parameters as sp
from lib.config.config_loader import (load_config, load_project_config,
                                      load_project_library)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.join(ROOT, "mareld2.yaml")
LIBRARY = os.path.join(ROOT, "fgconfig", "fg_library.yaml")


def test_repository_library_holds_no_site_values():
    assert sp.library_site_keys(load_config(LIBRARY)) == {}


def test_manifest_carries_the_box_values():
    entries = sp.project_entries(load_config(PROJECT))
    assert entries["krill"]["outside_density"] == 5.0
    assert entries["mackerel"]["outside_entry"] == [
        {"edge": "west"}, {"edge": "north", "from": 0.0, "to": 0.5}]
    assert entries["whiting"]["juvenile_stage"] == {
        "recruit_import": 0.0545, "adult_import": 0.1175, "emigration": [0.2, 0.3]}
    assert [e["name"] for e in entries["benthivorous_fish"]["spawning"]][:2] == ["cod", "haddock"]
    # Stage biology stays in the library.
    lib = load_config(LIBRARY)["species_definitions"]
    assert "graduation_rate" in lib["whiting"]["juvenile_stage"]
    assert "recruit_import" not in lib["whiting"]["juvenile_stage"]


def test_loader_builds_groups_with_the_site_values():
    fgs, *_ = load_project_config(PROJECT, grid_size=(6, 6), seed=1, mode="inference")
    assert fgs["krill"].params["outside_density"] == 5.0
    assert fgs["porpoises"].params["outside_entry_residents"] is True
    js = fgs["benthivorous_fish"].params["juvenile_stage"]
    assert js["recruit_import"] == pytest.approx(0.269)
    assert js["graduation_rate"] == load_config(LIBRARY)["species_definitions"][
        "benthivorous_fish"]["juvenile_stage"]["graduation_rate"]
    merged = load_project_library(PROJECT)["species_definitions"]
    assert merged["predatory_fish"]["descend_only_bed_depths"] == [100.0, 150.0, 250.0]


def test_project_value_wins_and_library_value_is_the_fallback():
    library = {"species_definitions": {
        "a": {"r_max": 1.0, "outside_density": 2.0, "outside_season": [1.0] * 12,
              "juvenile_stage": {"graduation_rate": 0.1, "recruit_import": 0.5}},
        "b": {"r_max": 2.0}}}
    project = {"decision_makers": [
        {"group_id": "a", "outside_density": 3.0, "juvenile_stage": {"emigration": [0.1, 0.0]}},
        {"group_id": "b", "initial_biomass_min": 1}]}
    merged = sp.merge_library(library, project)
    a = merged["species_definitions"]["a"]
    assert a["outside_density"] == 3.0 and a["outside_season"] == [1.0] * 12
    assert a["juvenile_stage"] == {"graduation_rate": 0.1, "recruit_import": 0.5,
                                   "emigration": [0.1, 0.0]}
    assert merged["species_definitions"]["b"] is library["species_definitions"]["b"]
    # The inputs are untouched.
    assert library["species_definitions"]["a"]["outside_density"] == 2.0
    assert "emigration" not in library["species_definitions"]["a"]["juvenile_stage"]
    # A project without site values reads the library object itself.
    assert sp.merge_library(library, {"decision_makers": [{"group_id": "a"}]}) is library


def test_stage_biology_on_the_project_is_refused():
    library = {"species_definitions": {"a": {"juvenile_stage": {"graduation_rate": 0.1}},
                                       "b": {"r_max": 1.0}}}
    with pytest.raises(ValueError, match="biology"):
        sp.merge_library(library, {"decision_makers": [
            {"group_id": "a", "juvenile_stage": {"graduation_rate": 0.2}}]})
    with pytest.raises(ValueError, match="no juvenile_stage"):
        sp.merge_library(library, {"decision_makers": [
            {"group_id": "b", "juvenile_stage": {"recruit_import": 0.2}}]})


def test_pop_and_store_move_the_values_in_place():
    spec = {"r_max": 1.0, "outside_density": 2.0, "spawning": [{"name": "x"}],
            "juvenile_stage": {"graduation_rate": 0.1, "recruit_import": 0.5}}
    site = sp.pop_site_values(spec)
    assert spec == {"r_max": 1.0, "juvenile_stage": {"graduation_rate": 0.1}}
    assert site == {"outside_density": 2.0, "spawning": [{"name": "x"}],
                    "juvenile_stage": {"recruit_import": 0.5}}
    kept = [{"name": "x"}]
    entry = {"group_id": "a", "initial_biomass_min": 5, "spawning": kept,
             "outside_fill": [0.5] * 12, "juvenile_stage": {"emigration": [0.1, 0.0]}}
    sp.store_site_values(entry, site)
    assert entry == {"group_id": "a", "initial_biomass_min": 5, "spawning": [{"name": "x"}],
                     "outside_density": 2.0, "juvenile_stage": {"recruit_import": 0.5}}
    assert entry["spawning"] is kept            # unchanged: the object (and its comments) kept
    sp.store_site_values(entry, {})
    assert entry == {"group_id": "a", "initial_biomass_min": 5}


def test_a_project_start_pattern_is_in_the_merged_spec():
    library = {"species_definitions": {"a": {"r_max": 1.0, "spawn": {"mode": "perlin"}},
                                       "b": {"r_max": 1.0}}}
    project = {"decision_makers": [{"group_id": "a", "spawn": {"mode": "uniform"}},
                                   {"group_id": "b", "spawn": {"mode": "equilibrium"}}]}
    merged = sp.merge_library(library, project)["species_definitions"]
    assert merged["a"]["spawn"] == {"mode": "uniform"} and merged["b"]["spawn"] == {"mode": "equilibrium"}
    assert library["species_definitions"]["a"]["spawn"] == {"mode": "perlin"}
    assert "spawn" not in library["species_definitions"]["b"]


def test_the_water_column_start_pattern_is_the_projects():
    # Its equilibrium pattern is the bed-depth entry table, a site value.
    assert "spawn" not in load_config(LIBRARY)["species_definitions"]["predatory_fish"]
    assert sp.project_entries(load_config(PROJECT))["predatory_fish"]["spawn"] == {"mode": "equilibrium"}


def test_a_project_without_site_values_loads(tmp_path):
    """The library alone is a consistent world: a new project needs no site
    value to load (its groups are then closed)."""
    import yaml
    project = load_config(PROJECT)
    for entry in sp.project_entries(project).values():
        sp.store_site_values(entry, {})
        entry.pop("spawn", None)
    text = yaml.safe_dump(project, sort_keys=False)
    for rel in ("maps/", "vindparker.npz"):
        text = text.replace(": " + rel, ": " + ROOT.replace(os.sep, "/") + "/" + rel)
    path = tmp_path / "bare.yaml"
    path.write_text(text, encoding="utf-8")
    fgs, *_ = load_project_config(str(path), grid_size=(6, 6), seed=1, mode="inference")
    assert fgs["krill"].params.get("outside_density") is None
    assert fgs["predatory_fish"].params.get("outside_entry_depth_table") is None

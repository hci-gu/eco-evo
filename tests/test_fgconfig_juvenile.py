"""FG editor: the Juvenile Stage rows and the Stage Access matrix (223.32).

The parsers are checked without a display; with one, an editor round trip
on the live library shows the block and the pair values and writes them
back unchanged.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fgconfig"))

pytest.importorskip("ruamel.yaml")
fgconfig = pytest.importorskip("fgconfig")
App = fgconfig.FGConfigApp

ROWS = {"juvenile_growth_ratio": "5.3", "juvenile_graduation_rate": "0.66",
        "juvenile_recruitment": "0, 0, 0, 0, 0, 1.7, 4.1, 4.2, 1.8, 0, 0, 0",
        "juvenile_start_share": "0.38",
        "juvenile_fishing_selectivity": "pelagic_trawling = 0.7, bottom_trawling = 1.5"}


def test_juvenile_rows_make_the_library_block():
    block, error = App._collect_juvenile_block(dict(ROWS), "planktivorous_fish")
    assert error is None
    assert block == {"growth_ratio": 5.3, "graduation_rate": 0.66,
                     "recruitment": [0, 0, 0, 0, 0, 1.7, 4.1, 4.2, 1.8, 0, 0, 0],
                     "start_share": 0.38,
                     "fishing_selectivity": {"pelagic_trawling": 0.7, "bottom_trawling": 1.5}}


def test_open_population_rows_round_trip():
    rows = dict(ROWS, juvenile_recruit_import="0.183", juvenile_emigration="1.1, 0.17")
    block, error = App._collect_juvenile_block(rows, "benthivorous_fish")
    assert error is None
    assert block["recruit_import"] == 0.183 and block["emigration"] == [1.1, 0.17]
    block, error = App._collect_juvenile_block(dict(rows, juvenile_emigration="1.1"), "x")
    assert block is None and error


def test_adult_import_round_trip():
    # Section 305: older immigrants into A.
    block, error = App._collect_juvenile_block(
        dict(ROWS, juvenile_recruit_import="0.0545", juvenile_adult_import="0.1175"), "whiting")
    assert error is None and block["adult_import"] == 0.1175 and block["recruit_import"] == 0.0545
    block, error = App._collect_juvenile_block(dict(ROWS, juvenile_adult_import=""), "whiting")
    assert error is None and "adult_import" not in block
    block, error = App._collect_juvenile_block(dict(ROWS, juvenile_adult_import="x"), "whiting")
    assert block is None and error


def test_recruit_depth_rows_round_trip():
    # Section 270: "depth: weight, ..." rows of the recruit import's shape.
    rows = dict(ROWS, juvenile_recruit_import="0.183",
                juvenile_recruit_depth_table="99.9: 2.71, 100: 1, 150: 0.21")
    block, error = App._collect_juvenile_block(rows, "benthivorous_fish")
    assert error is None
    assert block["recruit_depth_table"] == [{"depth_m": 99.9, "weight": 2.71},
                                            {"depth_m": 100.0, "weight": 1.0},
                                            {"depth_m": 150.0, "weight": 0.21}]
    for bad in ("99.9 2.71", "a: 1", "100: -1"):
        block, error = App._collect_juvenile_block(
            dict(rows, juvenile_recruit_depth_table=bad), "x")
        assert block is None and error
    block, error = App._collect_juvenile_block(       # a shape needs an import
        dict(ROWS, juvenile_recruit_depth_table="100: 1"), "x")
    assert block is None and error


def test_empty_growth_ratio_means_no_stage():
    assert App._collect_juvenile_block(dict(ROWS, juvenile_growth_ratio=""), "x") == (None, None)


@pytest.mark.parametrize("key,value", [
    ("juvenile_recruitment", "1, 2, 3"),
    ("juvenile_start_share", "1.2"),
    ("juvenile_graduation_rate", ""),
    ("juvenile_fishing_selectivity", "bottom_trawling"),
])
def test_bad_juvenile_rows_are_refused(key, value):
    block, error = App._collect_juvenile_block(dict(ROWS, **{key: value}), "x")
    assert block is None and error


def test_stage_access_cells():
    assert App._parse_stage_access("", {}) == (None, None)
    assert App._parse_stage_access("0.43, 0.027", {}) == ([0.43, 0.027], None)
    for bad in ("0.5", "1.2, 0", "0, 0", "a, b"):
        assert App._parse_stage_access(bad, {})[1]
    assert App._parse_stage_access("0.5, 0.5", {"accessible_fraction": 0.3})[1]
    # Section 244.9: on a prey without a Juvenile Stage one share, f_J = f_A.
    assert App._parse_stage_access("0.054, 0.054", {}, staged=False) == ([0.054, 0.054], None)
    assert "f_J = f_A" in App._parse_stage_access("0.87, 0.058", {}, staged=False)[1]


def test_editor_round_trip_on_the_live_library(tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        app = App(root)
        app.library_path = str(tmp_path / "lib.yaml")
        app.save_yaml = lambda data, path: None
        app.project_data["decision_makers"] = [
            {"group_id": "planktivorous_fish"}, {"group_id": "predatory_fish"}]
        app.project_data["non_decision_makers"] = [{"group_id": "zooplankton"}]
        species = app.global_library["species_definitions"]
        for gid in ("planktivorous_fish", "predatory_fish", "zooplankton"):
            app.current_fg_configs[gid] = species[gid]
        before = dict(species["planktivorous_fish"]["juvenile_stage"])
        pair = list(app.global_library["interaction_definitions"][
            "predatory_fish_preys_on_planktivorous_fish"]["stage_access"])
        app.update_fg_list()
        app.refresh_matrix()
        key = "predatory_fish_preys_on_planktivorous_fish"
        assert app.matrix_entries[key]["stage_access"].get() == ", ".join(f"{v:g}" for v in pair)
        index = [fg["group_id"] for fg in app.project_data["decision_makers"]].index("planktivorous_fish")
        app.fg_listbox.selection_clear(0, "end")
        app.fg_listbox.selection_set(index)
        app.on_fg_select("decision_makers")
        assert app.juvenile_vars["juvenile_growth_ratio"].get() == f"{before['growth_ratio']:g}"
        fgconfig.messagebox.showinfo = lambda *a, **k: None
        fgconfig.messagebox.showwarning = lambda *a, **k: None
        app.apply_fg_changes()
        after = species["planktivorous_fish"]["juvenile_stage"]
        assert dict(after) == before
        app.matrix_entries[key]["stage_access"].set("0.5, 0.2")
        app.apply_matrix_changes()
        assert list(app.global_library["interaction_definitions"][key]["stage_access"]) == [0.5, 0.2]
    finally:
        root.destroy()


def test_editor_keeps_the_recruit_depth_table(tmp_path):
    # Section 270: the Juvenile Stage block is rebuilt on Apply, so the
    # benthivores' recruit_depth_table must come back through its field.
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        app = App(root)
        app.library_path = str(tmp_path / "lib.yaml")
        app.save_yaml = lambda data, path: None
        # Section 375: the import and its shape sit on the project's entry.
        import copy
        from lib.config import site_parameters
        from lib.config.config_loader import load_config
        entry = copy.deepcopy(site_parameters.project_entries(
            load_config(str(ROOT / "mareld2.yaml")))["benthivorous_fish"])
        app.project_data["decision_makers"] = [entry]
        app.project_data["non_decision_makers"] = []
        species = app.global_library["species_definitions"]
        app.current_fg_configs["benthivorous_fish"] = species["benthivorous_fish"]
        before = [dict(r) for r in entry["juvenile_stage"]["recruit_depth_table"]]
        assert before
        stage_biology = dict(species["benthivorous_fish"]["juvenile_stage"])
        app.update_fg_list()
        app.fg_listbox.selection_clear(0, "end")
        app.fg_listbox.selection_set(0)
        app.on_fg_select("decision_makers")
        assert app.juvenile_vars["juvenile_recruit_depth_table"].get().startswith("99.9: 2.71")
        fgconfig.messagebox.showinfo = lambda *a, **k: None
        fgconfig.messagebox.showwarning = lambda *a, **k: None
        app.apply_fg_changes()
        after = [dict(r) for r in entry["juvenile_stage"]["recruit_depth_table"]]
        assert after == before
        assert entry["juvenile_stage"]["recruit_import"] == pytest.approx(0.269)
        # The library keeps the stage biology and gets no site value back.
        assert dict(species["benthivorous_fish"]["juvenile_stage"]) == stage_biology
    finally:
        root.destroy()

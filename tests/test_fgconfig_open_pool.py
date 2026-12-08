"""The FG editor carries the open pool and the pairs' depth tables
(section 245): shown, round-tripped unchanged, re-derived with r_max 0,
validated, and removed when the pool is closed or a cell emptied."""
import copy
import os
import sys

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "fgconfig"))

pytest.importorskip("ruamel.yaml")
fgconfig = pytest.importorskip("fgconfig")
from lib.config import site_parameters  # noqa: E402
from lib.config.config_loader import load_config  # noqa: E402
from lib.world.growth_budget import growth_budget  # noqa: E402

DMS = ["zooplankton", "planktivorous_fish", "predatory_fish", "mackerel",
       "benthivorous_fish", "whiting"]
NDMS = ["phytoplankton", "krill", "mobile_epifauna"]
PREDS = ("planktivorous_fish", "predatory_fish", "mackerel", "benthivorous_fish", "whiting")
# Section 375: the site values sit on mareld2.yaml's group entries.
_ENTRIES = site_parameters.project_entries(load_config(os.path.join(_ROOT, "mareld2.yaml")))


def _entry(gid):
    return copy.deepcopy({k: v for k, v in _ENTRIES[gid].items()
                          if k == "group_id" or k in site_parameters.SITE_KEYS
                          or k in (site_parameters.STAGE_BLOCK, site_parameters.START_KEY)})


class _View:
    """A group as the editor and the loader see it: the library's biology
    with the project entry's site values over it, read afresh each time."""

    def __init__(self, app, gid):
        self.app, self.gid = app, gid

    def spec(self):
        return site_parameters.merge_species(
            self.app.global_library["species_definitions"][self.gid],
            self.app._project_fg_entry(self.gid), self.gid)

    def snapshot(self):
        return copy.deepcopy(dict(self.spec()))

    def __getitem__(self, key):
        return self.spec()[key]

    def __contains__(self, key):
        return key in self.spec()

    def get(self, key, default=None):
        return self.spec().get(key, default)

    def in_library(self, key):
        return key in self.app.global_library["species_definitions"][self.gid]


@pytest.fixture
def app(monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    a = fgconfig.FGConfigApp(root)
    a.global_library = copy.deepcopy(a.global_library)
    shown = []
    monkeypatch.setattr(type(a), "save_yaml", lambda self, data, path: None)
    for name in ("showinfo", "showwarning", "showerror"):
        monkeypatch.setattr(fgconfig.messagebox, name,
                            lambda title, msg, *x, **k: shown.append((title, msg)))
    monkeypatch.setattr(fgconfig.messagebox, "askokcancel", lambda *x, **k: True)
    a.project_data["decision_makers"] = [_entry(g) for g in DMS]
    a.project_data["non_decision_makers"] = [_entry(g) for g in NDMS]
    species = a.global_library["species_definitions"]
    for gid in DMS + NDMS:
        a.current_fg_configs[gid] = species[gid]
    a.update_fg_list()
    a.refresh_matrix()
    a.shown = shown
    yield a
    root.destroy()


def _select_krill(app):
    # The list is sorted by display name; select by the project's order.
    ids = [fg["group_id"] for fg in app.project_data["non_decision_makers"]]
    app.ndm_listbox.selection_clear(0, "end")
    app.ndm_listbox.selection_set(ids.index("krill"))
    app.on_fg_select("non_decision_makers")


def test_depth_access_cells_round_trip(app):
    pairs = app.global_library["interaction_definitions"]
    before = {p: copy.deepcopy(pairs[f"{p}_preys_on_krill"]) for p in PREDS}
    for p in PREDS:
        assert app.matrix_entries[f"{p}_preys_on_krill"]["depth_access_table"].get()
    app.apply_matrix_changes()
    assert {p: pairs[f"{p}_preys_on_krill"] for p in PREDS} == before
    cell = app.matrix_entries["whiting_preys_on_krill"]["depth_access_table"]
    cell.set("50:1, 200:0")
    app.apply_matrix_changes()
    assert pairs["whiting_preys_on_krill"]["depth_access_table"] == [
        {"depth_m": 50.0, "factor": 1.0}, {"depth_m": 200.0, "factor": 0.0}]
    cell.set("50:1, 50:2")                      # repeated depth: refused
    app.apply_matrix_changes()
    assert pairs["whiting_preys_on_krill"]["depth_access_table"][0]["factor"] == 1.0
    cell.set("")
    app.apply_matrix_changes()
    assert "depth_access_table" not in pairs["whiting_preys_on_krill"]


def test_krill_fields_round_trip_and_rederive(app):
    entry = _View(app, "krill")
    before = entry.snapshot()
    _select_krill(app)
    v = app.ndm_prop_vars
    assert float(v["outside_density"].get()) == pytest.approx(5.0)
    assert len(v["outside_season"].get().split(",")) == 12
    assert len(app.outside_rows) == 7
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    for key in ("outside_density", "outside_exchange_rate", "outside_season",
                "outside_depth_table", "r_max"):
        assert entry[key] == before[key], key
    # Section 375: the site values stay on the project entry, out of the library.
    assert not entry.in_library("outside_density") and not entry.in_library("outside_depth_table")
    assert app._project_fg_entry("krill")["outside_density"] == 5.0
    budget = growth_budget("krill", app._merged_species_defs(),
                           app.global_library["interaction_definitions"],
                           active_predators=DMS + NDMS)
    assert float(entry["growth_rate"]) == pytest.approx(budget.growth_rate, rel=1e-5)


def test_bad_values_are_refused_and_closing_removes_the_pool(app):
    entry = _View(app, "krill")
    _select_krill(app)
    v = app.ndm_prop_vars
    v["outside_exchange_rate"].set("0")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_krill(app)
    v["outside_season"].set("1, 1, 1")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_krill(app)
    v["outside_exchange_rate"].set("1e-6")      # too weak to hold the pool
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid open pool"
    assert entry["outside_exchange_rate"] == pytest.approx(20.0 / 1460, rel=1e-6)
    _select_krill(app)
    v["outside_density"].set("")
    v["r_max"].set("0")
    app.apply_fg_changes()
    for key in ("outside_density", "outside_exchange_rate", "outside_season",
                "outside_depth_table"):
        assert key not in entry, key


def _select_dm(app, fg_id):
    ids = [fg["group_id"] for fg in app.project_data["decision_makers"]]
    app.fg_listbox.selection_clear(0, "end")
    app.fg_listbox.selection_set(ids.index(fg_id))
    app.on_fg_select("decision_makers")


def test_migrating_mackerel_round_trips_and_closes(app):
    """Section 246: the DM panel shows, keeps and re-derives the migration."""
    entry = _View(app, "mackerel")
    before = entry.snapshot()
    _select_dm(app, "mackerel")
    v = app.prop_vars
    assert v["outside_entry"].get() == "west, north:0-0.5"
    assert len(v["outside_fill"].get().split(",")) == 12
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    for key in ("outside_density", "outside_exchange_rate", "outside_season",
                "outside_fill", "outside_entry", "somatic_production"):
        assert entry[key] == before[key], key
    # Section 306: P replaces r_max and the feeding season.
    assert "r_max" not in entry and "feeding_season_months" not in entry
    budget = growth_budget("mackerel", app._merged_species_defs(),
                           app.global_library["interaction_definitions"],
                           active_predators=DMS + NDMS)
    assert float(entry["growth_rate"]) == pytest.approx(budget.growth_rate, rel=1e-5)
    _select_dm(app, "mackerel")
    v["outside_entry"].set("up")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_dm(app, "mackerel")
    v["outside_fill"].set("0.5, 0.5")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid open pool"
    _select_dm(app, "mackerel")
    v["outside_density"].set("")
    v["r_max"].set("0.255")
    app.apply_fg_changes()
    for key in ("outside_density", "outside_exchange_rate", "outside_season",
                "outside_fill", "outside_entry"):
        assert key not in entry, key


def test_start_fill_round_trips_and_empties(app):
    """Section 247: the DM panel shows, keeps, refuses and removes start_fill."""
    entry = _View(app, "planktivorous_fish")
    before = list(entry["start_fill"])
    _select_dm(app, "planktivorous_fish")
    v = app.prop_vars
    assert len(v["start_fill"].get().split(",")) == 12
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    assert entry["start_fill"] == before
    _select_dm(app, "planktivorous_fish")
    v["start_fill"].set("0.5, 1.2")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value" and entry["start_fill"] == before
    _select_dm(app, "planktivorous_fish")
    v["start_fill"].set("")
    app.apply_fg_changes()
    assert "start_fill" not in entry


def test_an_emptied_external_forces_field_keeps_the_kinds_default(app):
    # Section 259: 0 would anchor a drifter (a missing key is 1 for a non
    # decision maker, 0 for a decision maker).
    _select_krill(app)
    app.ndm_prop_vars["current_response"].set("")
    app.apply_fg_changes()
    assert app.current_fg_configs["krill"]["current_response"] == 1.0
    ids = [fg["group_id"] for fg in app.project_data["decision_makers"]]
    listbox = app._listbox_for("decision_makers")
    listbox.selection_clear(0, "end")
    listbox.selection_set(0)
    app.on_fg_select("decision_makers")
    app.prop_vars["current_response"].set("")
    app.apply_fg_changes()
    # The default is not written where the key was absent, and absent is 0.
    assert app.current_fg_configs[ids[0]].get("current_response", 0.0) == 0.0


def test_krill_seasons_round_trip_validate_and_empty(app):
    """Section 295: the krill's depth season and energy season are shown,
    round-tripped unchanged, refused when invalid, and removed when emptied
    or when the pool is closed."""
    entry = _View(app, "krill")
    before = entry.snapshot()
    _select_krill(app)
    v = app.ndm_prop_vars
    assert v["outside_depth_season"].get().count("|") == 1
    assert len(v["energy_season"].get().split(",")) == 12
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    assert entry["outside_depth_season"] == before["outside_depth_season"]
    assert entry["energy_season"] == before["energy_season"]
    _select_krill(app)
    v["outside_depth_season"].set("99.9: 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2")   # mean 2
    app.apply_fg_changes()
    assert app.shown[-1][0].startswith("Invalid")
    assert entry["outside_depth_season"] == before["outside_depth_season"]
    _select_krill(app)
    v["energy_season"].set("1, 1, 1")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_krill(app)
    v["energy_season"].set("")
    app.apply_fg_changes()
    assert "energy_season" not in entry
    _select_krill(app)
    v["outside_density"].set("")
    v["r_max"].set("0")
    app.apply_fg_changes()
    assert "outside_depth_season" not in entry


def test_water_column_depth_entry_and_descend_mask_round_trip(app):
    """Section 349: the DM panel shows, keeps, refuses and removes the bed-depth entry and the descend mask."""
    entry = _View(app, "predatory_fish")
    before = entry.snapshot()
    _select_dm(app, "predatory_fish")
    v = app.prop_vars
    assert v["outside_entry"].get() == ""
    assert v["descend_only_bed_depths"].get() == "100, 150, 250"
    assert v["outside_entry_depth_table"].get().startswith("0: 0.1856, 99.99: 0.1856")
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    for key in ("outside_entry_depth_table", "descend_only_bed_depths", "spawn"):
        assert entry[key] == before[key], key
    assert "outside_entry" not in entry
    # Section 375: the start pattern stays on the project entry.
    assert not entry.in_library("spawn")
    assert app._project_fg_entry("predatory_fish")["spawn"] == {"mode": "equilibrium"}
    _select_dm(app, "predatory_fish")
    v["descend_only_bed_depths"].set("150, 100")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value" and entry["descend_only_bed_depths"] == before["descend_only_bed_depths"]
    _select_dm(app, "predatory_fish")
    v["outside_entry"].set("west")                      # edges and a depth table together: the loader refuses it
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid open pool"
    _select_dm(app, "predatory_fish")
    v["outside_entry_depth_table"].set("0: 1, 150 3")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_dm(app, "predatory_fish")
    v["descend_only_bed_depths"].set("")
    v["outside_entry_depth_table"].set("")
    v["outside_entry"].set("west, north")
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown[-1:] if t.startswith("Invalid")], app.shown[-1:]
    assert "descend_only_bed_depths" not in entry and "outside_entry_depth_table" not in entry
    assert entry["outside_entry"] == [{"edge": "west"}, {"edge": "north"}]


def test_porpoise_residents_entry_round_trips_and_validates(app):
    """Section 364: the arrivals-join-residents field shows, keeps, refuses and removes."""
    entry = _View(app, "porpoises")
    app.project_data["decision_makers"].append(_entry("porpoises"))
    app.current_fg_configs["porpoises"] = app.global_library["species_definitions"]["porpoises"]
    before = entry.snapshot()
    app.update_fg_list()
    app.refresh_matrix()
    _select_dm(app, "porpoises")
    v = app.prop_vars
    assert v["outside_entry_residents"].get() == "true"
    app.apply_fg_changes()
    assert not [t for t, _ in app.shown if t.startswith("Invalid")], app.shown
    for key in ("outside_density", "outside_exchange_rate", "outside_season", "outside_fill",
                "outside_entry", "outside_entry_residents"):
        assert entry[key] == before[key], key
    _select_dm(app, "porpoises")
    v["outside_entry_residents"].set("maybe")
    app.apply_fg_changes()
    assert app.shown[-1][0] == "Invalid value"
    _select_dm(app, "porpoises")
    v["outside_entry_residents"].set("")
    app.apply_fg_changes()
    assert "outside_entry_residents" not in entry

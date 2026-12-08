"""Section 340: s* taken from the field mean fill (``growth_reference_fill``,
option A of resume 325.4) in the growth budget, shared by the loader and the
FG editor (lib/world/growth_budget.py)."""
import copy
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.world import growth_budget as gb  # noqa: E402

LAT = 58.15


@pytest.fixture(scope="module")
def library():
    from lib.config.config_loader import load_project_library  # section 375: with the site values
    lib = load_project_library(str(ROOT / "mareld2.yaml"))
    species, inter = lib["species_definitions"], lib["interaction_definitions"]
    active = [f for f, s in species.items() if isinstance(s, dict)]
    return species, inter, active


def _budget(library, fid, fill, latitude=None):
    species, inter, active = library
    spec = copy.deepcopy(species[fid])
    if fill is None:
        spec.pop(gb.FIELD_FILL_KEY, None)
    else:
        spec[gb.FIELD_FILL_KEY] = fill
    return gb.growth_budget(fid, species, inter, active, species=spec, latitude_deg=latitude)


@pytest.mark.parametrize("fid", ["benthivorous_fish", "whiting", "predatory_fish"])
def test_g_pays_p_at_the_field_fill(library, fid):
    """Without the key s* is the ideal-conditions value (1 for reserve_room);
    with it the gate is f - u and g scales by (s* - u)/(f - u)."""
    ideal = _budget(library, fid, None)
    field = _budget(library, fid, 0.6)
    assert not ideal.error and not field.error
    u = ideal.maintenance
    assert field.reference_fill == pytest.approx(0.6)
    assert field.field_fill == pytest.approx(0.6)
    assert field.gate == pytest.approx(0.6 - u)
    assert field.growth_rate / ideal.growth_rate == pytest.approx(
        (ideal.reference_fill - u) / (0.6 - u), rel=1e-9)


def test_set_point_window_gate_is_scaled(library):
    """With a reserve set point (271) the window gate is scaled by
    (f - u)/(target - u), target the window's mean fill."""
    ideal = _budget(library, "planktivorous_fish", None, LAT)
    field = _budget(library, "planktivorous_fish", 0.69, LAT)
    assert not ideal.error and not field.error
    u = ideal.maintenance
    assert field.window_share == pytest.approx(ideal.window_share)
    assert field.gate == pytest.approx(ideal.gate * (0.69 - u) / (ideal.reference_fill - u))
    assert field.reference_fill == pytest.approx(0.69)


@pytest.mark.parametrize("raw", [0, 0.0, "", None])
def test_zero_or_empty_is_off(library, raw):
    ideal = _budget(library, "whiting", None)
    off = _budget(library, "whiting", raw)
    assert not off.error and off.field_fill is None
    assert off.growth_rate == pytest.approx(ideal.growth_rate)


@pytest.mark.parametrize("raw", [1.2, -0.1, "x", float("nan"), 0.05])
def test_bad_fill_is_refused(library, raw):
    """Outside (0, 1], not a number, or at / below the starvation line u."""
    budget = _budget(library, "whiting", raw)
    assert budget.error and gb.FIELD_FILL_KEY in budget.error


def test_library_fish_groups_carry_the_field_fill(library):
    """Section 340: every fish group pays P at its field mean fill; section
    346 the mammals too; since section 353 a rate is paid at the fill it was
    measured at, so the mammals' r_max at the ideal fill s* = 1 (no field
    fill); the loader derives g from it (no budget error)."""
    species, inter, active = library
    want = {"planktivorous_fish": 0.69, "benthivorous_fish": 0.62, "whiting": 0.56,
            "predatory_fish": 0.71, "mackerel": 0.71}
    for fid, fill in want.items():
        assert gb.field_fill(species[fid]) == pytest.approx(fill)
        budget = gb.growth_budget(fid, species, inter, active, latitude_deg=LAT)
        assert not budget.error and budget.reference_fill == pytest.approx(fill)
    for fid in ("zooplankton", "porpoises", "seals"):
        assert gb.field_fill(species[fid]) is None
    for fid in ("porpoises", "seals"):
        budget = gb.growth_budget(fid, species, inter, active, latitude_deg=LAT)
        assert not budget.error and budget.reference_fill == pytest.approx(1.0)


def test_fg_editor_apply_keeps_the_field_fill_and_the_attack_rates(tmp_path):
    """An Apply on every fish group with the live library writes
    growth_reference_fill and every pair's max_intake_rate back unchanged;
    the field shows the value, and 0 turns it off."""
    pytest.importorskip("ruamel.yaml")
    tk = pytest.importorskip("tkinter")
    sys.path.insert(0, str(ROOT / "fgconfig"))
    fgconfig = pytest.importorskip("fgconfig")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    from unittest import mock
    target = tmp_path / "lib.yaml"
    target.write_text((ROOT / "fgconfig" / "fg_library.yaml").read_text())
    before = yaml.safe_load(target.read_text())
    fish = ("planktivorous_fish", "benthivorous_fish", "whiting", "predatory_fish", "mackerel")
    try:
        with mock.patch.object(fgconfig.messagebox, "showinfo"), \
                mock.patch.object(fgconfig.messagebox, "askyesno", return_value=True):
            app = fgconfig.FGConfigApp(root)
            app.load_project_from_path(str(ROOT / "mareld2.yaml"))
            app.library_path = str(target)
            ids = [fg["group_id"] for fg in app.project_data["decision_makers"]]
            for fid in fish:
                app.fg_listbox.selection_clear(0, "end")
                app.fg_listbox.selection_set(ids.index(fid))
                app.on_fg_select("decision_makers")
                shown = float(app.prop_vars[gb.FIELD_FILL_KEY].get())
                assert shown == pytest.approx(before["species_definitions"][fid][gb.FIELD_FILL_KEY])
                app.apply_fg_changes()
            after = yaml.safe_load(target.read_text())
            for fid in fish:
                assert after["species_definitions"][fid][gb.FIELD_FILL_KEY] == \
                    before["species_definitions"][fid][gb.FIELD_FILL_KEY]
            for key, pair in before["interaction_definitions"].items():
                if "max_intake_rate" in pair:
                    assert after["interaction_definitions"][key]["max_intake_rate"] == \
                        pytest.approx(pair["max_intake_rate"], rel=1e-6), key
            # 0 = off: the editor's convention for an optional key (OPTIONAL_ZERO_KEYS)
            # writes 0 over an existing value; the budget reads it as off.
            app.fg_listbox.selection_clear(0, "end")
            app.fg_listbox.selection_set(ids.index("whiting"))
            app.on_fg_select("decision_makers")
            app.prop_vars[gb.FIELD_FILL_KEY].set("0")
            app.apply_fg_changes()
            emptied = yaml.safe_load(target.read_text())["species_definitions"]["whiting"]
            assert gb.field_fill(emptied) is None
    finally:
        root.destroy()

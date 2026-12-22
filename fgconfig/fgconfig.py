import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import os
import codecs
import copy
import math
import sys
try:
    from ruamel.yaml import YAML
except ImportError:
    print("Error: The 'ruamel.yaml' library is required.")
    print("Run from the repository root with: uv run fgconfig/fgconfig.py")
    sys.exit(1)

# The editor is launched from inside fgconfig/, so make the project root
# importable to share the energy-balance gate with the runtime and tests
# (Section 67) instead of duplicating the formula here.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from lib.world.energy_balance import (  # noqa: E402
    REFERENCE_RESTING_COST,
    evaluate_energy_balance,
    intake_ceiling,
    net_assimilation,
    prey_energy,
    sda_fraction,
)
from lib.world.tick_time import LIBRARY_TICK_HOURS, tick_label  # noqa: E402
from lib.viz.i18n import FG_NAMES  # noqa: E402
from lib.world.daylight import (  # noqa: E402
    DEFAULT_THRESHOLD_DEG as DAYLIGHT_DEFAULT_THRESHOLD_DEG,
    parse_settings as parse_daylight_settings)
from lib.config import site_parameters  # noqa: E402
from lib.world.growth_budget import (  # noqa: E402
    PREYS_ON,
    TICKS_PER_YEAR,
    growth_budget,
    has_budget,
)

# Optional per-pair keys edited as matrices on the FG Interactions tab; an
# empty cell removes the key so the engine default applies (the predator's
# own attack rate, Holling type by diet breadth, a constant a, f = 1).
PAIR_OPTIONAL_KEYS = ("max_intake_rate", "functional_response",
                      "mixed_layer_reference_m", "accessible_fraction",
                      "food_threshold", "edibility_floor",
                      "edibility_half_saturation_umol_l")

# Section 275: an observation pair's encounter components per region, edited
# as "share:kappa, ..." on the FG Interactions tab (kappa per 6 h tick per
# t/km2 visible, inf = a diffuse target met wherever present).
ENCOUNTER_KEYS = ("encounter_own", "encounter_neighbour")

# Section 182: a grazing pair's edible share, both keys or neither.
EDIBILITY_KEYS = ("edibility_floor", "edibility_half_saturation_umol_l")


# Hover help for every input field (sibling module in fgconfig/).
_FGCONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
if _FGCONFIG_DIR not in sys.path:
    sys.path.insert(0, _FGCONFIG_DIR)
from field_help import Tooltip, attach_help, ndm_help_key  # noqa: E402

# Initialize YAML handler
yaml = YAML()
yaml.preserve_quotes = True
yaml.indent(mapping=2, sequence=4, offset=2)

class FGConfigApp:
    def __init__(self, root):
        self.root = root
        self._base_title = "Ecosystem FG Configuration Tool"
        self.root.title(self._base_title)
        self.root.geometry("1000x700")
        # Dirty-tracking: True when in-memory project_data has unsaved
        # changes vs. the YAML file on disk. The title bar gets a leading
        # '*' marker, and closing the window prompts to save.
        self._dirty = False

        self.library_path = os.path.join(os.path.dirname(__file__), "fg_library.yaml")
        self.recent_path = os.path.join(os.path.dirname(__file__), "recent_projects.txt")
        self.max_recent = 5
        self.recent_projects = self.load_recent_projects()
        self.project_path = None
        
        self.global_library = self.load_yaml(self.library_path) or {"species_definitions": {}, "interaction_definitions": {}}
        # Ensure default impact_definitions exist in the global library
        if "impact_definitions" not in self.global_library or not self.global_library.get("impact_definitions"):
            self.global_library["impact_definitions"] = {
                "bottom_trawling":  {"display_name": "Bottom Trawling"},
                "pelagic_trawling": {"display_name": "Pelagic Trawling"},
                "hunting":          {"display_name": "Hunting"},
                "logging":          {"display_name": "Logging"},
                "chemicals":        {"display_name": "Chemicals"},
                "windfarm_noise":   {"display_name": "Windfarm Noise"},
                "ship_traffic":     {"display_name": "Ship Traffic"},
                "turbidity":        {"display_name": "Turbidity"},
            }
            self.save_yaml(self.global_library, self.library_path)
        self.project_data = {
            "project_metadata": {"name": "New Project"},
            "simulation_settings": {},
            "decision_makers": [],
            "non_decision_makers": [],
            "impact_variables": []
        }
        self.current_fg_configs = {} # local project configs for active FGs

        # (widget, template) for every label whose text embeds the tick
        # length. _refresh_tick_labels() re-renders them when the tick
        # length changes. Populated by _make_prop_label during setup_ui.
        self._tick_label_widgets = []

        # Swedish name mapping for display: the live viewer's table
        # (lib/viz/i18n.py, section 212), so the two never disagree.
        self.sv_mapping = dict(FG_NAMES["sv"])

        self.setup_ui()

        # Hook window close (X button) to the save-prompt flow.
        try:
            self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        except Exception:
            pass

        # Tk-variable traces so editing the project name or reference grid
        # in the header row marks the project as dirty (these fields are
        # only persisted via save_project, but unsaved edits should still
        # be flagged).
        try:
            self.project_name_var.trace_add("write", lambda *_: self._mark_dirty())
            self.ref_grid_w_var.trace_add("write", lambda *_: self._mark_dirty())
            self.ref_grid_h_var.trace_add("write", lambda *_: self._mark_dirty())
            for _var in (self.daylight_enabled_var, self.daylight_lat_var,
                         self.daylight_start_var,
                         self.daylight_inference_start_var,
                         self.daylight_kd_var,
                         self.daylight_zmix_var, self.daylight_cloud_var,
                         self.temperature_enabled_var,
                         self.temperature_groups_var,
                         self.nutrients_enabled_var,
                         self.nutrients_sub_enabled_var,
                         *self.nutrients_vars.values()):
                _var.trace_add("write", lambda *_: self._mark_dirty())
            self.temperature_layers_text.bind(
                "<<Modified>>", self._on_temperature_layers_modified)
        except Exception:
            pass

    def _wheel_delta(self, event):
        """Normalisera ett scroll-event till en heltalsdelta (Linux Button-4/5,
        Windows/Mac <MouseWheel>). Returnerar None om eventet inte kan tolkas."""
        if getattr(event, "num", None) == 4:
            return -1
        if getattr(event, "num", None) == 5:
            return 1
        d = getattr(event, "delta", 0)
        if d:
            # På Windows är delta multiplar av 120; på macOS är den vanligen
            # +/-1..3. Klampa till minst 1 unit i rätt riktning.
            step = int(-1 * (d / 120)) if abs(d) >= 120 else (-1 if d > 0 else 1)
            if step == 0:
                step = -1 if d > 0 else 1
            return step
        return None

    def _active_scroll_canvas(self):
        """Returnera den tk.Canvas som är scrollbar i den aktiva notebook-tabben,
        eller None om ingen finns / tabben inte har någon känd canvas.

        Mappningen speglar notebook-ordningen i ``setup_ui``:
          idx 0  Project & FGs      -> self.project_canvas
          idx 1  Impacts            -> (ingen scrollable canvas)
          idx 2  FG Interactions    -> self.matrix_canvas
          idx 3  Impact Interactions-> self.impact_canvas
          idx 4  Inference          -> self.inference_canvas
        """
        try:
            active_idx = self.notebook.index(self.notebook.select())
        except Exception:
            return None
        cv_name = {
            0: "project_canvas",
            2: "matrix_canvas",
            3: "impact_canvas",
            4: "inference_canvas",
        }.get(active_idx)
        if cv_name is None:
            return None
        cv = getattr(self, cv_name, None)
        try:
            if cv is not None and cv.winfo_exists():
                return cv
        except Exception:
            pass
        return None

    def _on_mousewheel(self, event):
        """Handle mouse wheel and trackpad scroll events (vertical)."""
        Tooltip.hide_active()
        delta = self._wheel_delta(event)
        if delta is None:
            return
        cv = self._active_scroll_canvas()
        if cv is None:
            return
        if self._canvas_is_scrollable(cv, axis="y"):
            cv.yview_scroll(delta, "units")

    def _on_shift_mousewheel(self, event):
        """Handle horizontal scroll via Shift+wheel or trackpad horizontal gesture."""
        Tooltip.hide_active()
        delta = self._wheel_delta(event)
        if delta is None:
            return
        cv = self._active_scroll_canvas()
        if cv is None:
            return
        if self._canvas_is_scrollable(cv, axis="x"):
            cv.xview_scroll(delta, "units")

    @staticmethod
    def _canvas_is_scrollable(canvas, axis="y"):
        """Return True only if content size exceeds the visible canvas size along the given axis."""
        try:
            bbox = canvas.bbox("all")
            if not bbox:
                return False
            if axis == "y":
                return (bbox[3] - bbox[1]) > canvas.winfo_height()
            else:
                return (bbox[2] - bbox[0]) > canvas.winfo_width()
        except Exception:
            return False

    def load_yaml(self, path):
        if not os.path.exists(path):
            return None
        try:
            with open(path, 'rb') as f:
                content = f.read()
                if content.startswith(codecs.BOM_UTF8):
                    content = content[len(codecs.BOM_UTF8):]
                return yaml.load(content.decode('utf-8'))
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None

    def save_yaml(self, data, path):
        try:
            with open(path, 'wb') as f:
                f.write(codecs.BOM_UTF8)
                yaml.dump(data, f)
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save to {path}: {e}")

    # ------------------------------------------------------------------
    # Dirty-tracking helpers. The window title reflects the dirty state:
    #   "* <base> — <project_basename>"   when there are unsaved changes
    #   "<base> — <project_basename>"     when clean
    # When closing the window (X button or File>Exit) we prompt the user
    # to save / discard / cancel via _on_close.
    # ------------------------------------------------------------------
    def _update_title(self):
        title = self._base_title
        if getattr(self, 'project_path', None):
            title = f"{title} — {os.path.basename(self.project_path)}"
        if getattr(self, '_dirty', False):
            title = "* " + title
        try:
            self.root.title(title)
        except Exception:
            pass

    def _mark_dirty(self, *_args):
        if not getattr(self, '_dirty', False):
            self._dirty = True
            self._update_title()

    def _clear_dirty(self):
        if getattr(self, '_dirty', False):
            self._dirty = False
        self._update_title()

    def _on_close(self):
        """Window close / Exit handler. Prompts to save unsaved changes."""
        if not getattr(self, '_dirty', False):
            self.root.destroy()
            return
        resp = messagebox.askyesnocancel(
            "Unsaved Changes",
            "You have unsaved changes in this project.\n\n"
            "Do you want to save them before exiting?",
        )
        if resp is None:
            # Cancel — don't close.
            return
        if resp:
            saved = self.save_project()
            if not saved:
                # User cancelled the file dialog — abort close.
                return
        self.root.destroy()

    def setup_ui(self):
        # Menu
        menubar = tk.Menu(self.root)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="New Project", command=self.new_project)
        filemenu.add_command(label="Open Project", command=self.open_project)
        filemenu.add_command(label="Save Project", command=self.save_project)
        self.recent_menu = tk.Menu(filemenu, tearoff=0)
        filemenu.add_cascade(label="Open Recent", menu=self.recent_menu)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=filemenu)
        self.root.config(menu=menubar)
        self.refresh_recent_menu()

        # Main Layout
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(expand=1, fill="both")

        # Tab 1: Project & FGs
        self.project_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.project_tab, text="Project & FGs")
        self.setup_project_tab()

        # Tab 2: Impacts (impact variables list + per-impact editor)
        self.impacts_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.impacts_tab, text="Impacts")
        self.setup_impacts_tab()

        # Tab 3: FG Interactions
        self.matrix_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.matrix_tab, text="FG Interactions")

        # Tab 4: Impact Interactions
        self.impact_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.impact_tab, text="Impact Interactions")

        # Tab 5: Inference
        self.inference_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.inference_tab, text="Inference")
        self.setup_inference_tab()

        self.setup_matrix_tab()

    def setup_impacts_tab(self):
        # Dedicated tab hosting the "Impact Variables in Project" list and
        # the per-impact editor (value range, observable flag, spawn-strategy).
        # Layout mirrors the structure these widgets used to have inside the
        # Project tab before they were moved here.
        parent = self.impacts_tab

        # Impact Variables list in project
        impact_frame = ttk.LabelFrame(parent, text="Impact Variables in Project")
        impact_frame.pack(expand=False, fill="x", padx=10, pady=5)

        self.impact_listbox = tk.Listbox(impact_frame, exportselection=False, height=8)
        self.impact_listbox.pack(side="left", expand=True, fill="both", padx=5, pady=5)

        impact_btn_frame = ttk.Frame(impact_frame)
        impact_btn_frame.pack(side="right", fill="y", padx=5, pady=5)

        ttk.Button(impact_btn_frame, text="Add from Library", command=self.add_impact_from_library).pack(fill="x", pady=2)
        ttk.Button(impact_btn_frame, text="Remove Impact", command=self.remove_impact).pack(fill="x", pady=2)
        self.impact_mute_btn = ttk.Button(impact_btn_frame, text="Mute",
                                          command=self.toggle_mute_impact)
        self.impact_mute_btn.pack(fill="x", pady=2)
        self.impact_listbox.bind("<<ListboxSelect>>",
                                 lambda e: (self._refresh_mute_button_labels(),
                                            self.on_impact_select()))

        # Impact Editor: per-impact value range used to sample the impact map
        # uniformly per cell at training/inference time (replaces the old
        # PNG-based maps and zero dummies).
        self.impact_editor_frame = ttk.LabelFrame(parent, text="Impact Editor")
        self.impact_editor_frame.pack(fill="x", padx=10, pady=5)

        self.impact_editor_label_var = tk.StringVar(value="(no impact selected)")
        ttk.Label(self.impact_editor_frame, textvariable=self.impact_editor_label_var,
                  font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, columnspan=2,
                                                          sticky="w", padx=5, pady=(5, 2))

        range_lbl = ttk.Label(self.impact_editor_frame, text="Value Range")
        range_lbl.grid(row=1, column=0, sticky="w", padx=5, pady=2)
        attach_help(range_lbl, "impact_value_range")
        ie_min_var, ie_max_var = self._build_value_range_row(
            self.impact_editor_frame, row=1, help_key="impact_value_range")
        self.impact_value_min_var = ie_min_var
        self.impact_value_max_var = ie_max_var

        obs_lbl = ttk.Label(self.impact_editor_frame, text="Observable by policy")
        obs_lbl.grid(row=2, column=0, sticky="w", padx=5, pady=2)
        self.impact_observable_var = tk.BooleanVar(value=False)
        obs_row = ttk.Frame(self.impact_editor_frame)
        obs_row.grid(row=2, column=1, sticky="w", padx=5, pady=2)
        obs_cb = ttk.Checkbutton(obs_row,
                                 variable=self.impact_observable_var,
                                 command=self._on_impact_observable_toggled)
        obs_cb.pack(side="left")
        attach_help([obs_lbl, obs_cb], "impact_observable")
        # Section 300: the decision makers that observe it (empty = all).
        by_lbl = ttk.Label(obs_row, text="Observed by")
        by_lbl.pack(side="left", padx=(12, 4))
        self.impact_observed_by_var = tk.StringVar(value="")
        by_entry = ttk.Entry(obs_row, textvariable=self.impact_observed_by_var, width=36)
        by_entry.pack(side="left")
        attach_help([by_lbl, by_entry], "impact_observed_by")

        base_lbl = ttk.Label(self.impact_editor_frame, text="Baseline map")
        base_lbl.grid(row=3, column=0, sticky="w", padx=5, pady=2)
        base_row = ttk.Frame(self.impact_editor_frame)
        base_row.grid(row=3, column=1, sticky="w", padx=5, pady=2)
        # Drop / browse zone, thumbnail and Clear, as on the Inference tab.
        base_zone = tk.Frame(base_row, relief="groove", borderwidth=2,
                             width=260, height=60, bg="#f4f4f4")
        base_zone.pack(side="left", padx=(0, 6))
        base_zone.pack_propagate(False)
        self.impact_baseline_status_var = tk.StringVar(value="(none)")
        base_status = tk.Label(base_zone, textvariable=self.impact_baseline_status_var,
                               bg="#f4f4f4", wraplength=240, justify="center")
        base_status.place(relx=0.5, rely=0.5, anchor="center")
        self.impact_baseline_thumb = tk.Label(base_row, bg="#ffffff", width=8, height=4,
                                              relief="solid", borderwidth=1)
        self.impact_baseline_thumb.pack(side="left", padx=(0, 6))
        base_clear = ttk.Button(base_row, text="Clear",
                                command=self._impact_clear_baseline_map)
        base_clear.pack(side="left")
        self.impact_baseline_mute_var = tk.BooleanVar(value=False)
        self.impact_baseline_mute_cb = ttk.Checkbutton(
            base_row, text="Mute", variable=self.impact_baseline_mute_var,
            command=self._impact_toggle_baseline_mute)
        self.impact_baseline_mute_cb.pack(side="left", padx=(6, 0))
        for widget in (base_zone, base_status):
            widget.bind("<Button-1>", lambda _e: self._impact_browse_baseline_map())
        if self._dnd_available():
            for widget in (base_zone, base_status, self.impact_baseline_thumb, base_row):
                try:
                    widget.drop_target_register("DND_Files")  # type: ignore[attr-defined]
                    widget.dnd_bind("<<Drop>>",  # type: ignore[attr-defined]
                                    lambda e: self._impact_on_drop_baseline(e.data))
                except Exception:
                    pass
        attach_help([base_lbl, base_zone, base_status, base_clear], "impact_baseline_map")
        attach_help([self.impact_baseline_mute_cb], "impact_baseline_map_mute")

        self.impact_apply_btn = ttk.Button(self.impact_editor_frame,
                                           text="Apply Changes",
                                           command=self.apply_impact_changes)
        self.impact_apply_btn.grid(row=4, column=0, columnspan=2, pady=5)

        # Spawn-strategy editor for impact maps. Mirrors the per-FG spawn
        # editor (mode/parameters/preview/info) but writes back to the
        # impact_variables[i].spawn block. Used at training time to shape
        # the random impact field (still scaled to [value_min, value_max]).
        self.impact_spawn_frame = ttk.LabelFrame(
            self.impact_editor_frame, text="Spawn Strategy")
        self.impact_spawn_frame.grid(row=5, column=0, columnspan=2,
                                     sticky="ew", padx=5, pady=5)
        self.impact_spawn_vars = {}
        self.impact_spawn_vars["_owner_kind"] = "impact"
        self._build_spawn_editor(self.impact_spawn_frame, self.impact_spawn_vars)
        # Hidden by default; shown only for observable impacts. The Spawn
        # Strategy only governs how observable impact maps are populated;
        # non-observable impacts are zero-filled at training time, so the
        # editor is meaningless for them.
        self.impact_spawn_frame.grid_remove()

        self._set_impact_editor_enabled(False)

    def setup_project_tab(self):
        # Scrollable container for the whole project tab
        self.project_canvas = tk.Canvas(self.project_tab, highlightthickness=0)
        self.project_scrollbar = ttk.Scrollbar(self.project_tab, orient="vertical", command=self.project_canvas.yview)
        self.project_inner = ttk.Frame(self.project_canvas)

        self.project_inner.bind(
            "<Configure>",
            lambda e: self.project_canvas.configure(scrollregion=self.project_canvas.bbox("all"))
        )
        inner_window = self.project_canvas.create_window((0, 0), window=self.project_inner, anchor="nw")
        self.project_hscrollbar = ttk.Scrollbar(self.project_tab, orient="horizontal", command=self.project_canvas.xview)
        self.project_canvas.configure(
            yscrollcommand=self.project_scrollbar.set,
            xscrollcommand=self.project_hscrollbar.set,
        )

        # Expand inner frame to canvas width only when it would otherwise be narrower,
        # so horizontal scrolling kicks in when content is wider than the canvas.
        def _on_canvas_configure(event, win=inner_window, cv=self.project_canvas, inner=self.project_inner):
            req_w = inner.winfo_reqwidth()
            cv.itemconfigure(win, width=max(event.width, req_w))
        self.project_canvas.bind("<Configure>", _on_canvas_configure)

        self.project_hscrollbar.pack(side="bottom", fill="x")
        self.project_scrollbar.pack(side="right", fill="y")
        self.project_canvas.pack(side="left", expand=True, fill="both")

        # Project Info
        info_frame = ttk.LabelFrame(self.project_inner, text="Project Info")
        info_frame.pack(fill="x", padx=10, pady=5)
        
        # Layout: rad 0 = Project Name, rad 1 = Reference Grid.
        # Båda raderna delar samma kolumn-struktur i info_frame så att
        # Entry-fälten linjerar vertikalt:
        #   col 0: huvud-label ("Project Name:" / "Reference Grid ...:")
        #   col 1: "X:"-prefix (tom på namn-raden)
        #   col 2: första Entry (Project Name / X-värde)
        #   col 3: "Y:"-prefix (endast rad 1)
        #   col 4: andra Entry (Y-värde, endast rad 1)
        #   col 5: status-label (endast rad 1)
        name_lbl = ttk.Label(info_frame, text="Project Name:")
        name_lbl.grid(row=0, column=0, sticky="w", padx=5)
        self.project_name_var = tk.StringVar(value="New Project")
        # Project Name-Entry spänner över kolumnerna 2..4 så att fältet täcker
        # bägge X/Y-Entry-fälten nedan (inkl. "Y:"-prefix-label) och slutar
        # vid samma högerkant som Y-Entry. sticky="ew" gör att Entry:n växer
        # till hela columnspan-bredden.
        name_ent = ttk.Entry(info_frame, textvariable=self.project_name_var)
        name_ent.grid(row=0, column=2, columnspan=3, sticky="ew", padx=(0, 8))
        attach_help([name_lbl, name_ent], "project_name")

        # Reference grid size. All biomass values entered in the FG editor
        # ("Initial Total Biomass Range") and the Inference tab
        # ("Initial Biomass") are interpreted as if the simulation runs on a
        # grid of exactly reference_grid_width x reference_grid_height cells.
        # When train.py / inference.py are run on a grid of a different size,
        # the runtime (`load_project_config`) scales those values linearly by
        # (actual_cells / reference_cells), with a hard floor of 1 ton on the
        # scaled lower bound and on the scaled inference initial biomass.
        ref_lbl = ttk.Label(info_frame, text="Reference Grid (cells, X x Y, min 3):")
        ref_lbl.grid(row=1, column=0, sticky="w", padx=5, pady=(4, 0))
        self.ref_grid_w_var = tk.StringVar(value="60")
        self.ref_grid_h_var = tk.StringVar(value="60")

        # Live validation: only positive-integer input is accepted on keypress
        # (empty allowed as a transient state during editing). A separate
        # visual cue (red background + status label) flags values < 3 in real
        # time without blocking the typing — the user must still type "30"
        # via "3" then "0", and we cannot block "1" or "2" outright because
        # those are valid prefixes of "10", "20", etc. Clamping to >= 3
        # happens at save_project() and at load_project_from_path().
        MIN_REF = 3
        self.ref_grid_min = MIN_REF

        def _pos_int(s):
            return s == "" or (s.isdigit() and (s == "0" or not s.startswith("0")))
        vcmd_ref = (info_frame.register(_pos_int), "%P")
        ttk.Label(info_frame, text="X:").grid(row=1, column=1, sticky="w", padx=(0, 2), pady=(4, 0))
        self.ref_grid_w_entry = ttk.Entry(
            info_frame, textvariable=self.ref_grid_w_var, width=10,
            validate="key", validatecommand=vcmd_ref)
        self.ref_grid_w_entry.grid(row=1, column=2, sticky="w", padx=(0, 8), pady=(4, 0))
        ttk.Label(info_frame, text="Y:").grid(row=1, column=3, sticky="w", padx=(0, 2), pady=(4, 0))
        self.ref_grid_h_entry = ttk.Entry(
            info_frame, textvariable=self.ref_grid_h_var, width=10,
            validate="key", validatecommand=vcmd_ref)
        self.ref_grid_h_entry.grid(row=1, column=4, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([ref_lbl, self.ref_grid_w_entry, self.ref_grid_h_entry],
                    "ref_grid")

        # Status label that turns red when either field is < 3 (or empty).
        self.ref_grid_status_var = tk.StringVar(value="")
        self.ref_grid_status_lbl = tk.Label(
            info_frame, textvariable=self.ref_grid_status_var,
            fg="red", font=("TkDefaultFont", 9, "italic"))
        self.ref_grid_status_lbl.grid(row=1, column=5, sticky="w", padx=(8, 0), pady=(4, 0))

        # Daylight calendar (simulation_settings.daylight, section 137 in
        # mareld_resume.txt): light-dependent attack rates for the pairs
        # with a Dark Ratio, plus one light observation channel. Turning
        # it on or off changes the policies' input size, so checkpoints
        # trained with the other setting no longer load.
        daylight_lbl = ttk.Label(info_frame, text="Daylight calendar:")
        daylight_lbl.grid(row=2, column=0, sticky="w", padx=5, pady=(4, 0))
        self.daylight_enabled_var = tk.BooleanVar(value=False)
        self.daylight_lat_var = tk.StringVar(value="")
        self.daylight_start_var = tk.StringVar(value="random")
        self.daylight_inference_start_var = tk.StringVar(value="")
        daylight_cb = ttk.Checkbutton(info_frame, text="on",
                                      variable=self.daylight_enabled_var)
        daylight_cb.grid(row=2, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([daylight_lbl, daylight_cb], "daylight_enabled")
        daylight_frame = ttk.Frame(info_frame)
        daylight_frame.grid(row=2, column=2, columnspan=4, sticky="w",
                            pady=(4, 0))
        lat_lbl = ttk.Label(daylight_frame, text="Latitude (deg):")
        lat_lbl.pack(side="left")
        lat_ent = ttk.Entry(daylight_frame, textvariable=self.daylight_lat_var,
                            width=8)
        lat_ent.pack(side="left", padx=(2, 10))
        attach_help([lat_lbl, lat_ent], "daylight_latitude")
        start_lbl = ttk.Label(daylight_frame,
                              text="Start day (1-365 or random):")
        start_lbl.pack(side="left")
        start_ent = ttk.Entry(daylight_frame,
                              textvariable=self.daylight_start_var, width=8)
        start_ent.pack(side="left", padx=(2, 0))
        attach_help([start_lbl, start_ent], "daylight_start_day")
        # Inference worlds and the long-run probe (section 232.6): empty
        # = the start day above.
        inf_start_lbl = ttk.Label(daylight_frame,
                                  text="Inference start day:")
        inf_start_lbl.pack(side="left", padx=(10, 0))
        inf_start_ent = ttk.Entry(
            daylight_frame, textvariable=self.daylight_inference_start_var,
            width=8)
        inf_start_ent.pack(side="left", padx=(2, 0))
        attach_help([inf_start_lbl, inf_start_ent],
                    "daylight_inference_start_day")

        # Site light climate for light-limited producers (section 138):
        # Kd(PAR) and 12 monthly values (Jan..Dec, comma separated) of the
        # mixed-layer depth and of the cloud transmission.
        climate_lbl = ttk.Label(info_frame, text="Light climate:")
        climate_lbl.grid(row=3, column=0, sticky="w", padx=5, pady=(4, 0))
        attach_help(climate_lbl, "light_climate")
        self.daylight_kd_var = tk.StringVar(value="")
        self.daylight_zmix_var = tk.StringVar(value="")
        self.daylight_cloud_var = tk.StringVar(value="")
        # One row per input: Kd next to the heading, the two monthly
        # series on their own rows spanning the same width as the
        # project name, so all twelve values stay visible.
        climate_frame = ttk.Frame(info_frame)
        climate_frame.grid(row=3, column=2, columnspan=3, sticky="w",
                           pady=(4, 0))
        kd_lbl = ttk.Label(climate_frame, text="Kd(PAR) (1/m):")
        kd_lbl.pack(side="left")
        kd_ent = ttk.Entry(climate_frame, textvariable=self.daylight_kd_var,
                           width=8)
        kd_ent.pack(side="left", padx=(2, 0))
        attach_help([kd_lbl, kd_ent], "daylight_kd")
        zmix_lbl = ttk.Label(info_frame, text="    Mixed layer (m, Jan..Dec):")
        zmix_lbl.grid(row=4, column=0, sticky="w", padx=5, pady=(4, 0))
        zmix_ent = ttk.Entry(info_frame, textvariable=self.daylight_zmix_var)
        zmix_ent.grid(row=4, column=2, columnspan=3, sticky="ew", padx=(0, 8),
                      pady=(4, 0))
        attach_help([zmix_lbl, zmix_ent], "daylight_mixed_layer")
        cloud_lbl = ttk.Label(info_frame,
                              text="    Cloud transmission (Jan..Dec):")
        cloud_lbl.grid(row=5, column=0, sticky="w", padx=5, pady=(4, 0))
        cloud_ent = ttk.Entry(info_frame, textvariable=self.daylight_cloud_var)
        cloud_ent.grid(row=5, column=2, columnspan=3, sticky="ew", padx=(0, 8),
                       pady=(4, 0))
        attach_help([cloud_lbl, cloud_ent], "daylight_cloud")

        # Water temperature (simulation_settings.temperature, section 143):
        # Q10 metabolism of the groups with a Metabolism Q10, on the
        # daylight calendar above (it needs Daylight on). One layer per
        # line, "name: 12 monthly deg C (Jan..Dec)", and which layer each
        # group lives in. Adds no input channel: checkpoints stay valid.
        temp_lbl = ttk.Label(info_frame, text="Water temperature:")
        temp_lbl.grid(row=6, column=0, sticky="w", padx=5, pady=(4, 0))
        self.temperature_enabled_var = tk.BooleanVar(value=False)
        self.temperature_groups_var = tk.StringVar(value="")
        temp_cb = ttk.Checkbutton(info_frame, text="on",
                                  variable=self.temperature_enabled_var)
        temp_cb.grid(row=6, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([temp_lbl, temp_cb], "temperature_enabled")
        temperature_frame = ttk.Frame(info_frame)
        temperature_frame.grid(row=6, column=2, columnspan=3, sticky="ew",
                               pady=(4, 0))
        temperature_frame.columnconfigure(1, weight=1)
        groups_lbl = ttk.Label(temperature_frame,
                               text="Group layers (group=layer, ...):")
        groups_lbl.grid(row=0, column=0, sticky="w")
        groups_ent = ttk.Entry(temperature_frame,
                               textvariable=self.temperature_groups_var)
        groups_ent.grid(row=0, column=1, sticky="ew", padx=(2, 8))
        attach_help([groups_lbl, groups_ent], "temperature_group_layers")
        layers_lbl = ttk.Label(
            info_frame, text="    Layers (name: deg C Jan..Dec, one per line):")
        layers_lbl.grid(row=7, column=0, columnspan=2, sticky="nw", padx=5,
                        pady=(4, 0))
        self.temperature_layers_text = tk.Text(info_frame, height=3,
                                               width=60, wrap="none")
        self.temperature_layers_text.grid(
            row=7, column=2, columnspan=3, sticky="ew", padx=(0, 8),
            pady=(4, 0))
        attach_help([layers_lbl, self.temperature_layers_text],
                    "temperature_layers")

        # Depth map (simulation_settings.depth_map, section 207): metres per
        # cell for the whole project - K per cell from a group's Capacity by
        # Depth table, the equilibrium spawn and the env_driven 'depth' ref.
        # Drop / browse zone, thumbnail and Clear, as the baseline maps.
        depth_lbl = ttk.Label(info_frame, text="Depth map:")
        depth_lbl.grid(row=8, column=0, sticky="nw", padx=5, pady=(4, 0))
        depth_row = ttk.Frame(info_frame)
        depth_row.grid(row=8, column=1, columnspan=4, sticky="w", pady=(4, 0))
        depth_zone = tk.Frame(depth_row, relief="groove", borderwidth=2,
                              width=260, height=60, bg="#f4f4f4")
        depth_zone.pack(side="left", padx=(0, 6))
        depth_zone.pack_propagate(False)
        self.depth_map_status_var = tk.StringVar(value="(none)")
        depth_status = tk.Label(depth_zone, textvariable=self.depth_map_status_var,
                                bg="#f4f4f4", wraplength=240, justify="center")
        depth_status.place(relx=0.5, rely=0.5, anchor="center")
        self.depth_map_thumb = tk.Label(depth_row, bg="#ffffff", width=8, height=4,
                                        relief="solid", borderwidth=1)
        self.depth_map_thumb.pack(side="left", padx=(0, 6))
        depth_clear = ttk.Button(depth_row, text="Clear",
                                 command=self._clear_depth_map)
        depth_clear.pack(side="left")
        for widget in (depth_zone, depth_status):
            widget.bind("<Button-1>", lambda _e: self._browse_depth_map())
        if self._dnd_available():
            for widget in (depth_zone, depth_status, self.depth_map_thumb, depth_row):
                try:
                    widget.drop_target_register("DND_Files")  # type: ignore[attr-defined]
                    widget.dnd_bind("<<Drop>>",  # type: ignore[attr-defined]
                                    lambda e: self._on_drop_depth_map(e.data))
                except Exception:
                    pass
        attach_help([depth_lbl, depth_zone, depth_status, depth_clear], "depth_map")
        self._update_depth_map_view()

        # Nutrient pool (simulation_settings.nutrients, sections 172, 174,
        # 180): the light-limited producers grow on a per-cell nitrate pool
        # fed from below the mixed layer; optionally a subsurface layer with
        # its own producer between the mixed layer and Bottom, fed from a
        # deep reservoir. Needs the Daylight light climate (mixed layer).
        # Adds no input channel.
        self.nutrients_vars = {}
        self.nutrients_enabled_var = tk.BooleanVar(value=False)
        self.nutrients_sub_enabled_var = tk.BooleanVar(value=False)
        nut_lbl = ttk.Label(info_frame, text="Nutrients:")
        nut_lbl.grid(row=9, column=0, sticky="w", padx=5, pady=(4, 0))
        nut_cb = ttk.Checkbutton(info_frame, text="on",
                                 variable=self.nutrients_enabled_var)
        nut_cb.grid(row=9, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([nut_lbl, nut_cb], "nutrients_enabled")
        sub_lbl = ttk.Label(info_frame, text="    Subsurface layer:")
        sub_lbl.grid(row=13, column=0, sticky="w", padx=5, pady=(4, 0))
        sub_cb = ttk.Checkbutton(info_frame, text="on",
                                 variable=self.nutrients_sub_enabled_var)
        sub_cb.grid(row=13, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([sub_lbl, sub_cb], "nutrients_subsurface_layer")
        sub_frame = ttk.Frame(info_frame)
        sub_frame.grid(row=13, column=2, columnspan=3, sticky="w", pady=(4, 0))
        for key, text, width in (("bottom_m", "Bottom (m):", 8),
                                 ("light_attenuation_per_m", "Kd(PAR) in the layer (1/m):", 8)):
            var = tk.StringVar(value="")
            self.nutrients_vars[key] = var
            lbl = ttk.Label(sub_frame, text=text)
            lbl.pack(side="left")
            ent = ttk.Entry(sub_frame, textvariable=var, width=width)
            ent.pack(side="left", padx=(2, 10))
            attach_help([lbl, ent], f"nutrients_{key}")
        for row, key, text in (
                (10, "surface_umol_l", "    Surface nitrate (umol/l, Jan..Dec):"),
                (11, "sub_mixed_layer_umol_l", "    Below the mixed layer (umol/l, Jan..Dec):"),
                (12, "exchange_m_per_day", "    Exchange (m/day, one or Jan..Dec):"),
                (14, "reservoir_umol_l", "    Reservoir nitrate (umol/l, Jan..Dec):"),
                (15, "reservoir_exchange_m_per_day", "    Reservoir exchange (m/day, one or Jan..Dec):")):
            var = tk.StringVar(value="")
            self.nutrients_vars[key] = var
            lbl = ttk.Label(info_frame, text=text)
            lbl.grid(row=row, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 0))
            ent = ttk.Entry(info_frame, textvariable=var)
            ent.grid(row=row, column=2, columnspan=3, sticky="ew", padx=(0, 8),
                     pady=(4, 0))
            attach_help([lbl, ent], f"nutrients_{key}")

        # Section 308.9: the share of the GPU training worlds in which the
        # groups with "Random choice" ticked (Spawn Strategy) draw their
        # start pattern from the spawn templates; stored in
        # simulation_settings.spawn_mix.share, train_gpu --spawn-mix
        # overrides it.
        mix_lbl = ttk.Label(info_frame, text="Random spawn share (training worlds, 0-1):")
        mix_lbl.grid(row=16, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 0))
        self.spawn_mix_share_var = tk.StringVar(value="")
        mix_ent = ttk.Entry(info_frame, textvariable=self.spawn_mix_share_var, width=10)
        mix_ent.grid(row=16, column=2, sticky="w", padx=(0, 8), pady=(4, 0))
        attach_help([mix_lbl, mix_ent], "spawn_mix_share")

        # Section 311: the decision makers' bed-depth observation
        # (simulation_settings.depth_observation; needs the Depth map). Adds
        # five inputs per observing DM: checkpoints without them are refused.
        self.depth_obs_enabled_var = tk.BooleanVar(value=False)
        self.depth_obs_observers_var = tk.StringVar(value="")
        dob_lbl = ttk.Label(info_frame, text="Depth observation:")
        dob_lbl.grid(row=17, column=0, sticky="w", padx=5, pady=(4, 0))
        dob_cb = ttk.Checkbutton(info_frame, text="on", variable=self.depth_obs_enabled_var)
        dob_cb.grid(row=17, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        dob_frame = ttk.Frame(info_frame)
        dob_frame.grid(row=17, column=2, columnspan=3, sticky="w", pady=(4, 0))
        dob_obs_lbl = ttk.Label(dob_frame, text="Observers (ids, comma; empty = every DM):")
        dob_obs_lbl.pack(side="left")
        dob_ent = ttk.Entry(dob_frame, textvariable=self.depth_obs_observers_var, width=40)
        dob_ent.pack(side="left", padx=(2, 0))
        attach_help([dob_lbl, dob_cb], "depth_observation")
        attach_help([dob_obs_lbl, dob_ent], "depth_observation_observers")

        # Section 403: the water-temperature observation
        # (simulation_settings.temperature_observation; needs the Water
        # temperature block). One input per observing DM: checkpoints
        # without it are refused.
        self.temp_obs_enabled_var = tk.BooleanVar(value=False)
        self.temp_obs_observers_var = tk.StringVar(value="")
        tob_lbl = ttk.Label(info_frame, text="Temperature observation:")
        tob_lbl.grid(row=18, column=0, sticky="w", padx=5, pady=(4, 0))
        tob_cb = ttk.Checkbutton(info_frame, text="on", variable=self.temp_obs_enabled_var)
        tob_cb.grid(row=18, column=1, sticky="w", padx=(0, 8), pady=(4, 0))
        tob_frame = ttk.Frame(info_frame)
        tob_frame.grid(row=18, column=2, columnspan=3, sticky="w", pady=(4, 0))
        tob_obs_lbl = ttk.Label(tob_frame, text="Observers (ids, comma; empty = every DM with a layer):")
        tob_obs_lbl.pack(side="left")
        tob_ent = ttk.Entry(tob_frame, textvariable=self.temp_obs_observers_var, width=40)
        tob_ent.pack(side="left", padx=(2, 0))
        attach_help([tob_lbl, tob_cb], "temperature_observation")
        attach_help([tob_obs_lbl, tob_ent], "temperature_observation_observers")

        # tk.Entry supports a 'background' option that ttk.Entry does not.
        # We toggle a ttk style instead.
        try:
            _style = ttk.Style()
            _style.configure("Invalid.TEntry", fieldbackground="#ffd6d6")
        except Exception:
            pass

        def _validate_ref_live(*_args):
            def _state(val):
                if val == "":
                    return "empty"
                try:
                    iv = int(val)
                except ValueError:
                    return "bad"
                return "ok" if iv >= MIN_REF else "low"
            sw = _state(self.ref_grid_w_var.get())
            sh = _state(self.ref_grid_h_var.get())
            self.ref_grid_w_entry.configure(
                style="Invalid.TEntry" if sw != "ok" else "TEntry")
            self.ref_grid_h_entry.configure(
                style="Invalid.TEntry" if sh != "ok" else "TEntry")
            msgs = []
            if sw == "empty" or sh == "empty":
                msgs.append("ange värde")
            if sw == "low" or sh == "low":
                msgs.append(f"min {MIN_REF}×{MIN_REF}")
            self.ref_grid_status_var.set("; ".join(msgs))

        self._validate_ref_live = _validate_ref_live
        self.ref_grid_w_var.trace_add("write", _validate_ref_live)
        self.ref_grid_h_var.trace_add("write", _validate_ref_live)
        _validate_ref_live()

        # Two side-by-side FG frames: Decision Makers and Non Decision Makers
        fg_container = ttk.Frame(self.project_inner)
        fg_container.pack(expand=True, fill="both", padx=10, pady=5)

        # --- Decision Makers ---
        dm_frame = ttk.LabelFrame(fg_container, text="Decision Makers")
        dm_frame.pack(side="left", expand=True, fill="both", padx=(0, 5))

        self.fg_listbox = tk.Listbox(dm_frame, exportselection=False)
        self.fg_listbox.pack(side="left", expand=True, fill="both", padx=5, pady=5)
        self.fg_listbox.bind("<<ListboxSelect>>",
                             lambda e: self.on_fg_select("decision_makers"))

        dm_btn_frame = ttk.Frame(dm_frame)
        dm_btn_frame.pack(side="right", fill="y", padx=5, pady=5)
        ttk.Button(dm_btn_frame, text="Add from Library",
                   command=lambda: self.add_from_library("decision_makers")).pack(fill="x", pady=2)
        ttk.Button(dm_btn_frame, text="Add New FG",
                   command=lambda: self.add_new_fg("decision_makers")).pack(fill="x", pady=2)
        ttk.Button(dm_btn_frame, text="Remove FG",
                   command=lambda: self.remove_fg("decision_makers")).pack(fill="x", pady=2)
        # Dynamic Mute/Unmute button: toggles the muted flag on the selected FG.
        self.dm_mute_btn = ttk.Button(dm_btn_frame, text="Mute",
                                      command=lambda: self.toggle_mute_fg("decision_makers"))
        self.dm_mute_btn.pack(fill="x", pady=2)

        # --- Non Decision Makers ---
        ndm_frame = ttk.LabelFrame(fg_container, text="Non Decision Makers")
        ndm_frame.pack(side="left", expand=True, fill="both", padx=(5, 0))

        self.ndm_listbox = tk.Listbox(ndm_frame, exportselection=False)
        self.ndm_listbox.pack(side="left", expand=True, fill="both", padx=5, pady=5)
        self.ndm_listbox.bind("<<ListboxSelect>>",
                              lambda e: self.on_fg_select("non_decision_makers"))

        ndm_btn_frame = ttk.Frame(ndm_frame)
        ndm_btn_frame.pack(side="right", fill="y", padx=5, pady=5)
        ttk.Button(ndm_btn_frame, text="Add from Library",
                   command=lambda: self.add_from_library("non_decision_makers")).pack(fill="x", pady=2)
        ttk.Button(ndm_btn_frame, text="Add New FG",
                   command=lambda: self.add_new_fg("non_decision_makers")).pack(fill="x", pady=2)
        ttk.Button(ndm_btn_frame, text="Remove FG",
                   command=lambda: self.remove_fg("non_decision_makers")).pack(fill="x", pady=2)
        self.ndm_mute_btn = ttk.Button(ndm_btn_frame, text="Mute",
                                       command=lambda: self.toggle_mute_fg("non_decision_makers"))
        self.ndm_mute_btn.pack(fill="x", pady=2)

        # Track which list the FG editor is currently bound to
        self.active_fg_category = None

        # FG Editor for Decision Makers
        self.editor_frame = ttk.LabelFrame(self.project_inner, text="FG Editor")
        # Note: not packed here; on_fg_select shows/hides editors based on category.

        self.prop_vars = {}
        # Ranged rows whose [lo, hi] can change while the editor is open,
        # keyed by "<editor>:<param>". See _set_ranged_row_range.
        self._ranged_rows = {}
        # (label, key, type, lo, hi)
        # lo/hi define the allowed range; rows show "[lo, hi]" label and a
        # slider next to the Entry. For type=="range" the range applies to
        # both Min and Max sub-fields.
        # Labels containing "{tick}" are re-rendered by
        # _refresh_tick_labels() whenever the project's tick length
        # changes, so a per-tick input always states the duration it is
        # per. "{tick}" expands to e.g. "6 h" / "7 d". Section 97.
        main_props = [
            # Display only (viewer hover): the member species and shares.
            ("Member species (name = share; ...; others[n] = share; empty = none)", "member_species", "entry", 0.0, 0.0),
            ("Max Energy Reserve (ME_X MJ/ton)", "max_energy_reserve", "entry", 0.0, 10000.0),
            ("Energy Content (MJ/ton)", "energy_content", "entry", 0.0, 10000.0),
            # Section 140: a predator eats the reserve with each tonne.
            ("  Reserve eaten with the prey: reference fill (0-1; empty = lean body only)", "reserve_reference_fill", "entry", 0.0, 1.0),
            ("Resting Metabolism (MJ/ton/{tick})", "resting_metabolism", "entry", 0.0, 1000.0),
            # Water temperature (section 143; only with the project's
            # Water temperature on): Resting Metabolism x Q10^((T - t_ref)/10).
            ("  Metabolism Q10 (water temperature; 0 = off)", "metabolism_q10", "entry", 0.0, 5.0),
            ("  Metabolism t_ref (deg C of Resting Metabolism; empty = annual mean)", "metabolism_t_ref", "entry", -2.0, 30.0),
            # Section 181: the whole functional response x Q10^(T/10),
            # normalised to an annual mean of 1 (no t_ref).
            ("  Ingestion Q10 (water temperature, whole intake; 0 = off)", "ingestion_q10", "entry", 0.0, 5.0),
            ("  Growth Q10 (water temperature, reserve -> biomass; 0 = off)", "growth_q10", "entry", 0.0, 5.0),
            # Section 184: growth out of this tick's income, not the reserve.
            ("  Income growth kappa (share of intake for maintenance + growth; 0 = reserve-funded)", "income_growth_kappa", "entry", 0.0, 1.0),
            # Section 244: the new tonnes' material only from this tick's food.
            ("  Material growth share (share of intake that can become lean tissue; 0 = off)", "material_growth_share", "entry", 0.0, 1.0),
            ("  Feeding season (months per year the budget is paid in; 0 = 12)", "feeding_season_months", "entry", 0.0, 12.0),
            ("Maintenance Level (u_X, fraction)", "maintenance_level", "entry", 0.0, 1.0),
            # Section 247: the centre of the start reserve by month.
            ("  Start Fill (12 monthly field fills Jan..Dec, 0-1; empty = u +- 0.3 / 0.7)", "start_fill", "entry", 0.0, 1.0),
            # Sections 240, 241: appetite form, intake-proportional SDA and
            # the deposition-proportional growth cost.
            ("Appetite (gate or reserve_room; empty = gate)", "appetite", "entry", 0.0, 0.0),
            # Section 265: attack probabilities learned or fixed at 1.
            ("Attack choice (learned or fixed = attacks every prey met; empty = learned)", "attack_choice", "entry", 0.0, 0.0),
            ("  SDA fraction (share of the ingested energy; 0 = none)", "sda_fraction", "entry", 0.0, 0.99),
            ("  Growth cost (J per J deposited; 0 = none)", "growth_cost", "entry", 0.0, 5.0),
            # Section 246: a migrating decision maker (the box total
            # relaxes towards an outside density; ecosystem_env/open_pool.py).
            ("Outside Density (t/km2, box annual mean; migrating group; 0 = resident) [project]", "outside_density", "entry", 0.0, 100000.0),
            ("  Outside Exchange Rate k (1/{tick}) [project]", "outside_exchange_rate", "entry", 0.0, 10.0),
            ("  Outside Season (12 monthly factors Jan..Dec, mean ~1; empty = flat) [project]", "outside_season", "entry", 0.0, 10.0),
            ("  Arrival Fill (12 monthly reserve fills of the arriving fish, 0-1) [project]", "outside_fill", "entry", 0.0, 1.0),
            ("  Entry Edges (e.g. west, north:0-0.5) [project]", "outside_entry", "entry", 0.0, 0.0),
            # Section 349: arrivals by bed depth instead of edges (open_pool.ENTRY_DEPTH_KEY).
            ("  Entry by bed depth (depth m: weight, ...; replaces Entry Edges; empty = edges) [project]", "outside_entry_depth_table", "entry", 0.0, 0.0),
            # Section 364: arrivals join the cells holding a unit (open_pool.RESIDENT_KEY).
            ("  Arrivals join the residents (true; empty = the entry cells, which stay the fallback) [project]", "outside_entry_residents", "entry", 0.0, 0.0),
            # Section 349: moves into a shallower bed class are masked (habitat.descend_move_mask).
            ("Descend-only bed classes (class edges in m, e.g. 100, 150, 250; empty = off) [project]", "descend_only_bed_depths", "entry", 0.0, 0.0),
            ("Max Net Growth r_max (1/yr, literature, net of the field predation; 0 with no Gross production = set Max Growth by hand)", "r_max", "entry", 0.0, 100.0),
            # Sections 250, 306: g pays the measured gross production
            # (an open population's somatic production, or any group's).
            ("  Gross production P (1/yr, measured at ideal conditions; replaces r_max and the booked M2; 0 = off)", "somatic_production", "entry", 0.0, 1000.0),
            # Section 340: s* from the field mean fill (option A); only where the food binds.
            ("  Growth paid at fill s* (field mean reserve fill, 0-1; 0 = the ideal-conditions s*)", "growth_reference_fill", "entry", 0.0, 1.0),
            # Section 185: closes the logistic whose r the budget pays.
            ("  Regional carrying capacity K (t/km2, effective today; 0 = off)", "regional_carrying_capacity", "entry", 0.0, 100.0),
            # Section 202: share of the M1 loss returned to the nutrient pools.
            ("  Mortality regeneration (share of M1 back to the nutrient pools; 0 = off)", "mortality_regeneration", "entry", 0.0, 1.0),
            ("Max Growth (MG_X, fraction/{tick}; derived from r_max or Gross production)", "growth_rate", "entry", 0.0, 1.0),
            ("Starve Rate (catabolism coefficient on u - s, per {tick}; may exceed 1)", "starve_rate", "entry", 0.0, 100.0),
            # Section 324: the box tonnes are animals at sea; they pay the
            # rest cost of their time ashore (lib/world/haul_out.py).
            ("Time Ashore (share of the day hauled out; tonnes = animals at sea; 0 = off)", "ashore_share", "entry", 0.0, 0.99),
            ("Visibility Floor (default; overridable per predator)", "visibility_floor", "entry", 0.0, 1.0),
            ("Natural Mortality (fraction/{tick})", "natural_mortality", "entry", 0.0, 1.0),
            # Exposure-weighted M1 (section 139): shares of Natural
            # Mortality that follow the visible biomass and the light, or
            # that hit hidden biomass depth_risk_ratio times harder.
            ("  M1 Visual Share (0-1; hidden by Rest, follows light)", "m1_visual_share", "entry", 0.0, 1.0),
            ("  M1 Tactile Share (0-1; stronger at depth when hiding)", "m1_tactile_share", "entry", 0.0, 1.0),
            ("  Depth Risk Ratio (tactile risk hidden / visible; 0 = 1)", "depth_risk_ratio", "entry", 0.0, 20.0),
            ("  Hide Reference (hidden share at which M1 is the value above; 0 = 0.5)", "hide_reference", "entry", 0.0, 1.0),
            ("Max Intake Rate (fallback attack rate a, per {tick}; a pair's own a wins)", "max_intake_rate", "entry", 0.0, 1.0),
            ("Interference (Beddington-DeAngelis w, 1/ton, 0=off)", "interference", "entry", 0.0, 10.0),
            ("Movement Speed (cells/{tick})", "movement_speed", "entry", 0.0, 1.0),
            # Section 276: the time a 1 km move takes; the moving share
            # forages the rest of the tick.
            ("  Relocation speed (m/s, or share:speed, ...; empty = a move takes the whole tick)", "relocation_speed", "entry", 0.0, 0.0),
            ("Indivisible Weight (kg)", "min_split_biomass", "entry", 0.0, 1000.0),
            ("Extinction Threshold (× indiv. weight, 0=off)", "extinction_threshold_factor", "entry", 0.0, 5.0),
            ("External Forces (wind/currents; share carried, 0=off)", "current_response", "entry", 0.0, 1.0),
            ("Initial Total Biomass Range (ton)", "initial_biomass_range", "range", 0.0, 1000000.0),
        ]

        # Add a thin separator under every variable/input row so the eye
        # can easily follow which Entry belongs to which label. Rows are
        # consumed sequentially via ``grow`` so multi-row entries (biomass
        # range, action costs) can take more than one row without a
        # separator between their sub-rows.
        self.editor_frame.columnconfigure(1, weight=1)
        grow = 0
        for (label, key, type, lo, hi) in main_props:
            self._make_prop_label(self.editor_frame, label, help_key=key).grid(
                row=grow, column=0, sticky="w", padx=5, pady=2)
            if type == "entry":
                var = self._build_ranged_entry(self.editor_frame, grow, lo, hi,
                                               key=f"dm:{key}", help_key=key)
                self.prop_vars[key] = var
                grow += 1
            elif type == "range":
                # Min on its own row, Max on the next; sub-row labels go
                # into column 0 so the range-label/Entry/slider columns
                # line up with every other property row above.
                for sub_row, sub_text in ((grow + 1, "  Min:"), (grow + 2, "  Max:")):
                    sub_lbl = ttk.Label(self.editor_frame, text=sub_text)
                    sub_lbl.grid(row=sub_row, column=0, sticky="w", padx=5, pady=2)
                    attach_help(sub_lbl, key)
                min_var = self._build_ranged_entry(
                    self.editor_frame, grow + 1, lo, hi, is_int=True,
                    help_key=key)
                max_var = self._build_ranged_entry(
                    self.editor_frame, grow + 2, lo, hi, is_int=True,
                    help_key=key)
                self._link_minmax(min_var, max_var)
                self.prop_vars["initial_biomass_min"] = min_var
                self.prop_vars["initial_biomass_max"] = max_var
                grow += 3
            ttk.Separator(self.editor_frame, orient="horizontal").grid(
                row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
            grow += 1

        # Section 274: re-anchored after the warm-up (a project setting).
        grow = self._build_reanchor_row(self.editor_frame, grow, "dm")

        # Action Costs: header on its own row, Eat and Move each on their
        # own row matching the standard ranged-entry column layout. No
        # separators between the three sub-rows.
        action_costs_lbl = ttk.Label(self.editor_frame, text="Action Costs")
        action_costs_lbl.grid(row=grow, column=0, sticky="w", padx=5, pady=2)
        attach_help(action_costs_lbl, "action_costs")
        action_costs = [
            ("  Eat:", "feeding_cost", 1.0, 10.0),
            ("  Move:", "movement_cost", 1.0, 10.0),
        ]
        for j, (label, key, lo, hi) in enumerate(action_costs):
            cost_lbl = ttk.Label(self.editor_frame, text=label)
            cost_lbl.grid(row=grow + 1 + j, column=0, sticky="w", padx=5, pady=2)
            attach_help(cost_lbl, key)
            var = self._build_ranged_entry(self.editor_frame, grow + 1 + j,
                                           lo, hi, help_key=key)
            self.prop_vars[key] = var
        grow += 1 + len(action_costs)

        ttk.Separator(self.editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1

        # Juvenile compartment (stages.py, section 223.32): the library's
        # nested ``juvenile_stage`` block, one row per key. Empty Growth
        # Ratio = no juvenile stage (the block is removed on Apply).
        juvenile_lbl = ttk.Label(self.editor_frame, text="Juvenile Stage")
        juvenile_lbl.grid(row=grow, column=0, sticky="w", padx=5, pady=2)
        attach_help(juvenile_lbl, "juvenile_stage")
        grow += 1
        juvenile_rows = [
            ("  Growth ratio kappa (juvenile / adult growth per tonne; empty = no stage)", "juvenile_growth_ratio", "entry", 0.0, 100.0),
            ("  Graduation rate gamma (1/yr)", "juvenile_graduation_rate", "entry", 0.0, 100.0),
            ("  Recruitment rho (12 monthly values, Jan..Dec)", "juvenile_recruitment", "entry", 0.0, 1000.0),
            ("  Start share J/B (1 or 12 monthly values, 0-1)", "juvenile_start_share", "entry", 0.0, 1.0),
            ("  Fishing selectivity (impact = s_J, ...; unset = 1)", "juvenile_fishing_selectivity", "entry", 0.0, 100.0),
            # Section 250: the open population (stages.exchange).
            ("  Recruit import (t/km2/yr into J; empty = own recruitment) [project]", "juvenile_recruit_import", "entry", 0.0, 1000.0),
            # Section 305: older immigrants into A.
            ("  Adult import (t/km2/yr into A; empty = none) [project]", "juvenile_adult_import", "entry", 0.0, 1000.0),
            ("  Emigration e_J, e_A (1/yr; empty = none) [project]", "juvenile_emigration", "entry", 0.0, 100.0),
            # Section 270: the recruit import's shape by bed depth.
            ("  Recruit depth shape (depth m: weight, ...; empty = uniform) [project]", "juvenile_recruit_depth_table", "entry", 0.0, 1000.0),
            # Section 321: the stage package (stages.py).
            ("  Stage M1 M1_J, M1_A (1/yr; empty = the flat Natural Mortality)", "juvenile_natural_mortality", "entry", 0.0, 100.0),
        ]
        self.juvenile_vars = {}
        for (label, key, _type, _lo, _hi) in juvenile_rows:
            self._make_prop_label(self.editor_frame, label, help_key=key).grid(
                row=grow, column=0, sticky="w", padx=5, pady=2)
            var = tk.StringVar(value="")
            entry = ttk.Entry(self.editor_frame, textvariable=var, width=40)
            entry.grid(row=grow, column=1, sticky="ew", padx=5, pady=2)
            attach_help(entry, key)
            self.juvenile_vars[key] = var
            grow += 1
        # Section 321: stage growth (the growth ceiling g_A (kappa J + A)).
        self._make_prop_label(self.editor_frame,
                              "  Stage growth (ceiling g_A (kappa J + A); needs Stage M1)",
                              help_key="juvenile_stage_growth").grid(
            row=grow, column=0, sticky="w", padx=5, pady=2)
        stage_growth_var = tk.BooleanVar(value=False)
        stage_growth_box = ttk.Checkbutton(self.editor_frame, variable=stage_growth_var)
        stage_growth_box.grid(row=grow, column=1, sticky="w", padx=5, pady=2)
        attach_help(stage_growth_box, "juvenile_stage_growth")
        self.juvenile_vars["juvenile_stage_growth"] = stage_growth_var
        grow += 1
        # Section 409: the juveniles' leg of the group's migration
        # (stages.outside_exchange); a site value, written to the project.
        self._make_prop_label(self.editor_frame,
                              "  Juveniles exchange with the outside (needs Outside Density) [project]",
                              help_key="juvenile_outside_exchange").grid(
            row=grow, column=0, sticky="w", padx=5, pady=2)
        outside_exchange_var = tk.BooleanVar(value=False)
        outside_exchange_box = ttk.Checkbutton(self.editor_frame, variable=outside_exchange_var)
        outside_exchange_box.grid(row=grow, column=1, sticky="w", padx=5, pady=2)
        attach_help(outside_exchange_box, "juvenile_outside_exchange")
        self.juvenile_vars["juvenile_outside_exchange"] = outside_exchange_var
        grow += 1
        ttk.Separator(self.editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1

        # Reserve set point (section 271, lib/world/set_point.py): the
        # library's nested ``reserve_set_point`` block. Empty Depth = no
        # set point (the block is removed on Apply).
        set_point_lbl = ttk.Label(self.editor_frame, text="Reserve Set Point")
        set_point_lbl.grid(row=grow, column=0, sticky="w", padx=5, pady=2)
        attach_help(set_point_lbl, "reserve_set_point")
        grow += 1
        set_point_rows = [
            ("  Depth (fall of the member's target, 0-1; empty = none)", "set_point_depth"),
            ("  Member share (biomass share that defends it, 0-1)", "set_point_member_share"),
            ("  Onset day length (h, falling days)", "set_point_onset_day_length_h"),
            ("  Low day length (h, rising days)", "set_point_low_day_length_h"),
            ("  Top day length (h, rising days; target full again)", "set_point_top_day_length_h"),
            ("  Observed (room channel; 1 = yes, 0 = no)", "set_point_observed"),
        ]
        self.set_point_vars = {}
        for (label, key) in set_point_rows:
            self._make_prop_label(self.editor_frame, label, help_key=key).grid(
                row=grow, column=0, sticky="w", padx=5, pady=2)
            var = tk.StringVar(value="")
            entry = ttk.Entry(self.editor_frame, textvariable=var, width=40)
            entry.grid(row=grow, column=1, sticky="ew", padx=5, pady=2)
            attach_help(entry, key)
            self.set_point_vars[key] = var
            grow += 1
        ttk.Separator(self.editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1
        # Spawning in the box (section 279, lib/world/spawning.py): the
        # project's ``spawning`` list (section 375), one line per entry. Empty = none.
        self._make_prop_label(
            self.editor_frame,
            "Spawning [project] (one line per member:\n name | share | gamete MJ/t/yr | "
            "reserve share |\n fast cut | fast loss MJ/t/d | days | start | end)",
            help_key="spawning").grid(row=grow, column=0, sticky="nw", padx=5, pady=2)
        self.spawning_text = tk.Text(self.editor_frame, width=40, height=5, wrap="none")
        self.spawning_text.grid(row=grow, column=1, sticky="ew", padx=5, pady=2)
        attach_help(self.spawning_text, "spawning")
        grow += 1
        ttk.Separator(self.editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1
        # Derived growth-rate breakdown (lib/world/growth_budget.py), one
        # label per budget term; filled by _update_editor_growth_display.
        self.growth_info_frame = ttk.Frame(self.editor_frame)
        self.growth_info_frame.grid(row=grow, column=0, columnspan=2,
                                    sticky="w", padx=5, pady=(0, 2))
        grow += 1
        ttk.Button(self.editor_frame, text="Apply Changes", command=self.apply_fg_changes).grid(
            row=grow, column=0, columnspan=2, pady=5)
        grow += 1

        # Spawn Strategy editor (DM) — nested LabelFrame inside FG Editor
        self.spawn_frame = ttk.LabelFrame(self.editor_frame, text="Spawn Strategy")
        self.spawn_frame.grid(row=grow, column=0, columnspan=2,
                              sticky="ew", padx=5, pady=(8, 5))
        self.spawn_vars = {}
        self.spawn_vars["_owner_kind"] = "dm_fg"
        self._build_spawn_editor(self.spawn_frame, self.spawn_vars)

        # FG Editor for Non Decision Makers
        self.ndm_editor_frame = ttk.LabelFrame(self.project_inner, text="FG Editor")
        # Note: not packed here; on_fg_select shows/hides editors based on category.

        self.ndm_prop_vars = {}
        # (label, key, type, lo, hi)
        ndm_props = [
            # Display only (viewer hover): the member taxa and shares.
            ("Member species (name = share; ...; others[n] = share; empty = none)", "member_species", "entry", 0.0, 0.0),
            ("Net Growth r_max (1/yr, literature, net of the field predation; 0 = Gross production, set Max Growth by hand, or derived for an open pool)", "r_max", "entry", 0.0, 100.0),
            # Sections 268, 306: the measured gross production (an open
            # pool's local P/B, or any group's); g = P / ticks per year.
            ("  Gross production P (1/yr, measured at ideal conditions; replaces r_max and the booked M2; 0 = off)", "somatic_production", "entry", 0.0, 1000.0),
            ("Max Growth (fraction/{tick}; derived from r_max or Gross production)", "growth_rate", "entry", 0.0, 1.0),
            # Own losses of the producer (section 173).
            ("Natural Mortality M1 (fraction/{tick}; respiration, sinking, lysis)", "natural_mortality", "entry", 0.0, 1.0),
            ("Max Carrying Capacity (ton/cell)", "max_carrying_capacity", "entry", 0.0, 100000.0),
            ("Energy Content (MJ/ton)", "energy_content", "entry", 0.0, 10000.0),
            ("Seed Rate (fraction of cc/{tick})", "seed_rate", "entry", 0.0, 1.0),
            # Benthic refuge with exchange (section 223.12).
            ("Exposed Share phi (refuge: accessible part, 0-1; 0 = no refuge)", "exposed_share", "entry", 0.0, 1.0),
            ("Refuge Exchange Rate k (1/{tick}; relaxes the accessible part to phi B)", "refuge_exchange_rate", "entry", 0.0, 10.0),
            # Open pool (section 245): density set outside the box.
            ("Outside Density (t/km2, box mean; open pool; 0 = closed) [project]", "outside_density", "entry", 0.0, 100000.0),
            ("Outside Exchange Rate k (1/{tick}; relaxes B to the outside density) [project]", "outside_exchange_rate", "entry", 0.0, 10.0),
            ("Outside Season (12 monthly factors Jan..Dec, mean ~1; empty = flat) [project]", "outside_season", "entry", 0.0, 10.0),
            # Section 295: the layout by month over bed depth and the energy by month.
            ("  Outside Depth Season (depth m: 12 factors Jan..Dec | ...; open pool; empty = none) [project]", "outside_depth_season", "entry", 0.0, 0.0),
            ("Energy Season (12 monthly factors on the energy as prey, mean ~1; empty = constant)", "energy_season", "entry", 0.0, 10.0),
            # Light-limited growth on the daylight calendar (section 138).
            ("Light Saturation I_k (umol photons/m2/s; 1 or 12 monthly values; 0 = off)", "light_saturation", "entry", 0.0, 5000.0),
            ("Light Reference Day (day of year Max Growth applies; 0 = 105, mid April)", "light_reference_day", "entry", 0.0, 365.0),
            # Two-layer water column (section 180).
            ("Water Layer (mixed or subsurface; empty = mixed)", "water_layer", "entry", 0.0, 0.0),
            # Nutrient pool (section 172); inert unless the project
            # enables simulation_settings.nutrients.
            ("Nutrient Half-Saturation k_N (umol N/l; 0 = logistic, no pool)", "nutrient_half_saturation", "entry", 0.0, 100.0),
            ("Nutrient Yield (ton/cell per umol N/l in a 1 m column)", "nutrient_yield", "entry", 0.0, 100.0),
            ("Grazing Regeneration (share of grazed biomass returned to the pool)", "grazing_regeneration", "entry", 0.0, 1.0),
            ("Stress Loss Max (fraction/{tick} when nutrients are exhausted; 0 = off)", "stress_loss_max", "entry", 0.0, 1.0),
            ("Stress Loss Shape c (0 = 0.1, ERSEM)", "stress_loss_shape", "entry", 0.0, 10.0),
            ("Stress Regeneration (share of the stress loss returned to the pool)", "stress_regeneration", "entry", 0.0, 1.0),
            # Grazing non decision makers (section 177: microzooplankton).
            ("Growth Efficiency (grazer: t grown per t eaten)", "growth_efficiency", "entry", 0.0, 1.0),
            ("Excretion Regeneration (grazer: share of the uneaten-into-growth part returned to the prey's pool)", "excretion_regeneration", "entry", 0.0, 1.0),
            # Section 202.
            ("Egestion Regeneration (grazer: share of the egesta returned to the prey's pool)", "egestion_regeneration", "entry", 0.0, 1.0),
            ("Mortality Regeneration (share of M1 back to the nutrient pools)", "mortality_regeneration", "entry", 0.0, 1.0),
            ("Grazing Q10 (grazer; 0 = none)", "grazing_q10", "entry", 0.0, 10.0),
            ("Grazing Reference Temperature (deg C)", "grazing_t_ref", "entry", -5.0, 40.0),
            ("External Forces (wind/currents; share carried, 0=off)", "current_response", "entry", 0.0, 1.0),
            ("Initial Total Biomass Range (ton)", "initial_biomass_range", "range", 0.0, 1000000.0),
        ]
        self.ndm_editor_frame.columnconfigure(1, weight=1)
        grow = 0
        for (label, key, type, lo, hi) in ndm_props:
            hkey = ndm_help_key(key)
            self._make_prop_label(self.ndm_editor_frame, label, help_key=hkey).grid(
                row=grow, column=0, sticky="w", padx=5, pady=2)
            if type == "range":
                for sub_row, sub_text in ((grow + 1, "  Min:"), (grow + 2, "  Max:")):
                    sub_lbl = ttk.Label(self.ndm_editor_frame, text=sub_text)
                    sub_lbl.grid(row=sub_row, column=0, sticky="w", padx=5, pady=2)
                    attach_help(sub_lbl, hkey)
                min_var = self._build_ranged_entry(
                    self.ndm_editor_frame, grow + 1, lo, hi, is_int=True,
                    help_key=hkey)
                max_var = self._build_ranged_entry(
                    self.ndm_editor_frame, grow + 2, lo, hi, is_int=True,
                    help_key=hkey)
                self._link_minmax(min_var, max_var)
                self.ndm_prop_vars["initial_biomass_min"] = min_var
                self.ndm_prop_vars["initial_biomass_max"] = max_var
                grow += 3
            else:
                var = self._build_ranged_entry(self.ndm_editor_frame, grow, lo, hi,
                                               key=f"ndm:{key}", help_key=hkey)
                self.ndm_prop_vars[key] = var
                grow += 1
            ttk.Separator(self.ndm_editor_frame, orient="horizontal").grid(
                row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
            grow += 1

        grow = self._build_reanchor_row(self.ndm_editor_frame, grow, "ndm")

        # Capacity by depth (capacity_depth_table, section 207): rows of
        # depth (m) -> K (t/cell) read on the project's depth map; the
        # preview shows K on that map.
        cap_lbl = ttk.Label(self.ndm_editor_frame,
                            text="Capacity by Depth (depth m -> K ton/cell; empty = Max Carrying Capacity)")
        cap_lbl.grid(row=grow, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 0))
        attach_help(cap_lbl, "capacity_depth_table")
        grow += 1
        cap_box = ttk.Frame(self.ndm_editor_frame)
        cap_box.grid(row=grow, column=0, columnspan=2, sticky="w", padx=5, pady=2)
        self.capacity_rows_frame = ttk.Frame(cap_box)
        self.capacity_rows_frame.pack(side="left", anchor="n")
        ttk.Label(self.capacity_rows_frame, text="Depth (m)").grid(row=0, column=0, sticky="w")
        ttk.Label(self.capacity_rows_frame, text="K (ton/cell)").grid(row=0, column=1, sticky="w")
        self.capacity_rows = []
        cap_side = ttk.Frame(cap_box)
        cap_side.pack(side="left", anchor="n", padx=(12, 0))
        self.capacity_preview_thumb = tk.Label(cap_side, bg="#ffffff", width=8, height=4,
                                               relief="solid", borderwidth=1)
        self.capacity_preview_thumb.pack(anchor="w")
        self.capacity_preview_var = tk.StringVar(value="")
        ttk.Label(cap_side, textvariable=self.capacity_preview_var,
                  wraplength=260, justify="left").pack(anchor="w", pady=(2, 0))
        add_row_btn = ttk.Button(cap_side, text="Add Row",
                                 command=lambda: self._add_capacity_row())
        add_row_btn.pack(anchor="w", pady=(4, 0))
        attach_help(add_row_btn, "capacity_depth_table")
        grow += 1
        ttk.Separator(self.ndm_editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1

        # Outside density by depth (outside_depth_table, section 245): the
        # shape of an open pool's outside density over the cells' depth,
        # renormalised to an equal-cell mean of 1 on the depth map.
        out_lbl = ttk.Label(self.ndm_editor_frame,
                            text="Outside Density by Depth [project] (depth m -> weight; open pool; empty = flat)")
        out_lbl.grid(row=grow, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 0))
        attach_help(out_lbl, "outside_depth_table")
        grow += 1
        out_box = ttk.Frame(self.ndm_editor_frame)
        out_box.grid(row=grow, column=0, columnspan=2, sticky="w", padx=5, pady=2)
        self.outside_rows_frame = ttk.Frame(out_box)
        self.outside_rows_frame.pack(side="left", anchor="n")
        ttk.Label(self.outside_rows_frame, text="Depth (m)").grid(row=0, column=0, sticky="w")
        ttk.Label(self.outside_rows_frame, text="Weight").grid(row=0, column=1, sticky="w")
        self.outside_rows = []
        out_side = ttk.Frame(out_box)
        out_side.pack(side="left", anchor="n", padx=(12, 0))
        self.outside_preview_var = tk.StringVar(value="")
        ttk.Label(out_side, textvariable=self.outside_preview_var,
                  wraplength=260, justify="left").pack(anchor="w")
        out_btn = ttk.Button(out_side, text="Add Row",
                             command=lambda: self._add_outside_row())
        out_btn.pack(anchor="w", pady=(4, 0))
        attach_help(out_btn, "outside_depth_table")
        grow += 1
        ttk.Separator(self.ndm_editor_frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        grow += 1

        self.ndm_growth_info_frame = ttk.Frame(self.ndm_editor_frame)
        self.ndm_growth_info_frame.grid(row=grow, column=0, columnspan=2,
                                        sticky="w", padx=5, pady=(0, 2))
        grow += 1
        ttk.Button(self.ndm_editor_frame, text="Apply Changes", command=self.apply_fg_changes).grid(
            row=grow, column=0, columnspan=2, pady=5
        )
        grow += 1
        # Re-derive the displayed growth_rate whenever an input of the
        # budget is edited: r_max, M1, u and, through the ideal reserve s*
        # (section 160), the energy inputs.
        for _k in self.GROWTH_BUDGET_KEYS:
            if _k in self.prop_vars:
                self.prop_vars[_k].trace_add(
                    "write", lambda *_a: self._update_editor_growth_display())
        self.ndm_prop_vars["r_max"].trace_add(
            "write", lambda *_a: self._update_editor_growth_display())

        # Spawn Strategy editor (NDM) — nested LabelFrame inside FG Editor
        self.ndm_spawn_frame = ttk.LabelFrame(self.ndm_editor_frame, text="Spawn Strategy")
        self.ndm_spawn_frame.grid(row=grow, column=0, columnspan=2,
                                  sticky="ew", padx=5, pady=(8, 5))
        self.ndm_spawn_vars = {}
        self.ndm_spawn_vars["_owner_kind"] = "ndm_fg"
        self._build_spawn_editor(self.ndm_spawn_frame, self.ndm_spawn_vars)

    # ------------------------------------------------------------------
    # Spawn-strategy editor (per-FG)
    # ------------------------------------------------------------------
    SPAWN_MODES = ("uniform", "perlin", "colony", "env_driven", "equilibrium")
    # Display labels shown in the dropdown; internal keys remain lowercase.
    SPAWN_MODE_LABELS = {
        "uniform": "Uniform",
        "perlin": "Perlin",
        "colony": "Colony",
        "env_driven": "Env-driven",
        "equilibrium": "Equilibrium",
    }
    SPAWN_MODE_KEYS = {v: k for k, v in {
        "uniform": "Uniform",
        "perlin": "Perlin",
        "colony": "Colony",
        "env_driven": "Env-driven",
        "equilibrium": "Equilibrium",
    }.items()}
    SPAWN_MODE_HELP = {
        "uniform": (
            "Uniform\n"
            "\n"
            "Spreads biomass evenly across all allowed cells "
            "(Dirichlet-style), with no spatial correlation. This is "
            "the default behaviour and does not break any previous "
            "contracts. The per-cell floor (5·min_split) is still "
            "applied by the allocator.\n"
            "\n"
            "Parameters: none."
        ),
        "perlin": (
            "Perlin / fBm\n"
            "\n"
            "Creates coherent fields by summing low-pass filtered "
            "noise layers (fractal Brownian motion). Suitable for "
            "plankton, benthic communities and fish schools where "
            "the biology forms patches rather than an even mat.\n"
            "\n"
            "Scale: wavelength in cells — controls patch size. "
            "Larger = fewer, bigger patches.\n"
            "Octaves: number of frequency layers (1-6). More = finer "
            "structure on top of the base patches.\n"
            "Persistence: amplitude falloff per octave (0-1). Lower "
            "= cleaner low frequency.\n"
            "Lacunarity: frequency multiplier per octave (~2.0).\n"
            "Threshold: cell values below this are clamped to zero "
            "before normalisation (for sharper patch edges).\n"
            "Min frac of max: relative floor for surviving cells. "
            "After threshold, any non-zero cell is lifted to at "
            "least this fraction of the strongest cell (0 = off, "
            "0.1 = no active cell below 10% of the max). Cells "
            "already zeroed by threshold stay zero. High values "
            "(>0.5) flatten the field towards uniform."
        ),
        "colony": (
            "Colony\n"
            "\n"
            "Places N colony centres and smears the biomass with a "
            "Gaussian kernel around each centre. Intended for apex "
            "predators (seals, porpoises, seabirds) which have small "
            "populations in local aggregates, and addresses the "
            "documented 'frozen apex predator' effect where "
            "scattered spawning produces sub-threshold one-hot "
            "lock-in.\n"
            "\n"
            "N_colonies: number of colony centres.\n"
            "Sigma_cells: Gaussian width in cells around each centre.\n"
            "\n"
            "Amplitude_mode:\n"
            "  uniform (default, legacy): every centre contributes "
            "amplitude 1.0 and colonies combine by SUM. For biomass the "
            "field is normalised to the drawn total; for an impact it "
            "is min-max stretched so the strongest cell hits vmax.\n"
            "  jitter: every centre gets an INDEPENDENT amplitude "
            "amp ~ Uniform(amplitude_min, amplitude_max), colonies "
            "combine by MAX (not sum), and the field is NOT stretched "
            "— isolated centres land at exactly vmin + (vmax − vmin)·amp. "
            "Best for "
            "impacts that represent physical sources of different "
            "strength (e.g. noise sources at different dB levels) so "
            "the policy is trained against a heterogeneous mix of "
            "source intensities.\n"
            "Amplitude_min / amplitude_max: relative bounds in [0, 1] "
            "for the per-centre amplitude in jitter mode, relative to "
            "the [vmin, vmax] range."
        ),
        "env_driven": (
            "Env-driven\n"
            "\n"
            "The per-cell weight is a linear combination of "
            "reference fields (another FG's biomass or the project's "
            "depth map) plus an optional Perlin overlay. "
            "Useful when a species' distribution should follow "
            "already computed layers — e.g. zooplankton following "
            "phytoplankton.\n"
            "\n"
            "Floor: subtracted from the weight; cells at or below it "
            "get nothing (a threshold).\n"
            "Noise_amp: amplitude of the Perlin overlay (0 = none).\n"
            "Noise_scale: wavelength of the overlay in cells.\n"
            "Min frac of max: relative floor for surviving cells. "
            "Any non-zero cell is lifted to at least this fraction "
            "of the strongest cell (0 = off). Cells zeroed by the "
            "floor parameter stay zero.\n"
            "\n"
            "Refs: each row references another FG's freshly spawned "
            "biomass field. Name = FG id (e.g. 'phytoplankton'), "
            "Weight = signed multiplier (negative inverts), Transform "
            "= linear/exp/invert/gauss_smooth. Use this to make "
            "zooplankton follow phytoplankton. 'depth' refers to the "
            "project's depth map (simulation_settings.depth_map, metres) "
            "when it has one; the preview draws that map, every other ref "
            "a stand-in pattern."
        ),
        "equilibrium": (
            "Equilibrium\n"
            "\n"
            "For a hand-set logistic non decision maker (the benthos). "
            "The start pattern is today's equilibrium per cell, "
            "B* = K(c) (1 - (F(c) + M2) / r): K(c) from the "
            "capacity_depth_table on the project's depth map (or the "
            "scalar K), F(c) the yearly loss of the group's impacts on "
            "their active baseline maps (today's fishing; none for a "
            "muted map), M2 the checked "
            "predation pairs on the group, r the growth rate per year. "
            "The total still comes from the initial biomass. No "
            "randomness. The preview is the group's B* on the project's "
            "depth map and baseline impact maps, with the Capacity by "
            "Depth rows as typed (uniform without a project).\n"
            "\n"
            "Parameters: none."
        ),
    }
    SPAWN_PARAM_SCHEMA = {
        "uniform": [],
        "perlin": [
            ("scale", "Scale (cells)", "float", 12.0),
            ("octaves", "Octaves", "int", 4),
            ("persistence", "Persistence", "float", 0.5),
            ("lacunarity", "Lacunarity", "float", 2.0),
            ("threshold", "Threshold", "float", 0.0),
            ("min_frac_of_max", "Min frac of max", "float", 0.0),
        ],
        "colony": [
            ("n_colonies", "N colonies", "int", 3),
            ("sigma_cells", "Sigma (cells)", "float", 2.5),
            ("amplitude_mode", "Amplitude mode",
             "choice:uniform,jitter", "uniform"),
            ("amplitude_min", "Amplitude min (rel.)", "float", 0.0),
            ("amplitude_max", "Amplitude max (rel.)", "float", 1.0),
        ],
        "env_driven": [
            ("floor", "Floor", "float", 0.0),
            ("noise_amp", "Noise amplitude", "float", 0.0),
            ("noise_scale", "Noise scale (cells)", "float", 4.0),
            ("min_frac_of_max", "Min frac of max", "float", 0.0),
        ],
        "equilibrium": [],
    }
    # Transform options available for env_driven refs (mirrors
    # lib/spawn/strategies.py: weights_env_driven).
    SPAWN_REF_TRANSFORMS = ("linear", "exp", "invert", "gauss_smooth")

    def _build_spawn_editor(self, parent, vars_store):
        """Build the per-FG spawn strategy editor inside ``parent``.

        ``parent`` is expected to be a dedicated container (e.g. a LabelFrame)
        that this method fills via ``pack``. Layout:
            - top row: mode dropdown
            - content row: parameters (left) | preview (middle) | Info (right)
        ``vars_store`` is populated with::
            'mode_var', 'param_vars' (dict key->tk.StringVar/BooleanVar),
            'param_frame', 'preview_canvas', '_preview_image' (kept alive),
            '_preview_after_id' (debounce token).
        """
        outer = ttk.Frame(parent)
        outer.pack(side="top", fill="x", anchor="w", padx=8, pady=6)

        if vars_store.get("_owner_kind") in ("dm_fg", "ndm_fg"):
            # Section 308.9: the group draws its start pattern per GPU
            # training world (simulation_settings.spawn_mix.groups; the
            # share is in Project Info). Written with Apply Changes.
            random_var = tk.BooleanVar(value=False)
            random_cb = ttk.Checkbutton(outer, text="Random choice", variable=random_var)
            random_cb.pack(side="top", anchor="w", pady=(0, 4))
            attach_help(random_cb, "spawn_random")
            vars_store["random_var"] = random_var

        # Mode row
        mode_row = ttk.Frame(outer)
        mode_row.pack(side="top", fill="x", anchor="w")
        mode_lbl = ttk.Label(mode_row, text="Mode:")
        mode_lbl.pack(side="left", padx=(0, 4))
        mode_var = tk.StringVar(value=self.SPAWN_MODE_LABELS["uniform"])
        mode_cb = ttk.Combobox(mode_row, textvariable=mode_var,
                               values=[self.SPAWN_MODE_LABELS[m] for m in self.SPAWN_MODES],
                               state="readonly", width=12)
        mode_cb.pack(side="left", padx=(0, 8))
        attach_help([mode_lbl, mode_cb],
                    "impact_spawn_mode"
                    if vars_store.get("_owner_kind") == "impact"
                    else "spawn_mode")

        # Templates row: dropdown filtered by current mode + Save / Delete.
        # Templates are stored per (FG or impact) and per spawn mode in the
        # project file under ``spawn_templates: {<mode>: {<name>: {...}}}``;
        # see _on_save_spawn_template / _on_delete_spawn_template.
        tpl_row = ttk.Frame(outer)
        tpl_row.pack(side="top", fill="x", anchor="w", pady=(4, 0))
        tpl_lbl = ttk.Label(tpl_row, text="Templates:")
        tpl_lbl.pack(side="left", padx=(0, 4))
        template_var = tk.StringVar(value="")
        template_cb = ttk.Combobox(tpl_row, textvariable=template_var,
                                   values=[], state="readonly", width=20)
        template_cb.pack(side="left", padx=(0, 8))
        attach_help([tpl_lbl, template_cb], "spawn_templates")
        save_btn = ttk.Button(
            tpl_row, text="Save",
            command=lambda vs=vars_store: self._on_save_spawn_template(vs))
        save_btn.pack(side="left", padx=(0, 4))
        delete_btn = ttk.Button(
            tpl_row, text="Delete",
            command=lambda vs=vars_store: self._on_delete_spawn_template(vs))
        delete_btn.pack(side="left")

        vars_store["template_var"] = template_var
        vars_store["template_cb"] = template_cb
        vars_store["template_save_btn"] = save_btn
        vars_store["template_delete_btn"] = delete_btn

        def _on_template_pick(*_a):
            name = template_var.get()
            if not name:
                return
            self._on_apply_spawn_template(vars_store, name)

        template_cb.bind("<<ComboboxSelected>>", _on_template_pick)

        # Content row: params on left, preview on right
        content = ttk.Frame(outer)
        content.pack(side="top", fill="x", anchor="w", pady=(4, 0))

        param_frame = ttk.Frame(content)
        param_frame.pack(side="left", anchor="nw", padx=(0, 12))

        preview_frame = ttk.Frame(content)
        preview_frame.pack(side="left", anchor="nw")
        ttk.Label(preview_frame, text="Preview", font=("TkDefaultFont", 8)).pack(anchor="w")
        preview_canvas = tk.Canvas(preview_frame, width=120, height=120,
                                   bg="#202020", highlightthickness=1,
                                   highlightbackground="#888888")
        preview_canvas.pack(anchor="w")

        # Help panel to the right of the preview, inside the FG editor frame.
        help_frame = ttk.LabelFrame(content, text="Info")
        help_frame.pack(side="left", anchor="nw", padx=(12, 0), fill="y")
        help_label = ttk.Label(help_frame, text="", justify="left",
                               wraplength=260, anchor="nw",
                               font=("TkDefaultFont", 8))
        help_label.pack(side="top", anchor="nw", padx=6, pady=4)

        vars_store["mode_var"] = mode_var
        vars_store["param_vars"] = {}
        vars_store["param_frame"] = param_frame
        vars_store["preview_canvas"] = preview_canvas
        vars_store["help_label"] = help_label
        vars_store["_preview_image"] = None
        vars_store["_preview_after_id"] = None
        vars_store["_param_widgets"] = []

        def _on_mode_change(*_a):
            self._rebuild_spawn_params(vars_store)
            self._update_spawn_help(vars_store)
            self._schedule_spawn_preview(vars_store)
            # Templates are per-mode: refresh the dropdown so only
            # entries saved under the current mode are listed.
            self._refresh_spawn_template_list(vars_store)

        mode_var.trace_add("write", _on_mode_change)

        # Initial build (uniform → empty param frame, but still schedules preview)
        self._rebuild_spawn_params(vars_store)
        self._update_spawn_help(vars_store)
        self._schedule_spawn_preview(vars_store)
        self._refresh_spawn_template_list(vars_store)

    def _update_spawn_help(self, vars_store):
        """Update the help panel text for the currently selected spawn mode."""
        lbl = vars_store.get("help_label")
        if lbl is None:
            return
        mode = self.SPAWN_MODE_KEYS.get(vars_store["mode_var"].get(), vars_store["mode_var"].get())
        text = self.SPAWN_MODE_HELP.get(mode, "")
        try:
            lbl.configure(text=text)
        except Exception:
            pass

    def _rebuild_spawn_params(self, vars_store):
        """Rebuild the parameter sub-frame to match the current mode."""
        frame = vars_store["param_frame"]
        for w in vars_store.get("_param_widgets", []):
            try:
                w.destroy()
            except Exception:
                pass
        vars_store["_param_widgets"] = []
        vars_store["param_vars"] = {}
        # Reset refs-editor state; only env_driven repopulates it below.
        vars_store["refs_rows"] = []
        vars_store["refs_frame"] = None

        mode = self.SPAWN_MODE_KEYS.get(vars_store["mode_var"].get(), vars_store["mode_var"].get())
        schema = self.SPAWN_PARAM_SCHEMA.get(mode, [])

        if not schema and mode != "env_driven":
            placeholder = ttk.Label(frame, text="(no parameters)",
                                    foreground="#888888")
            placeholder.grid(row=0, column=0, sticky="w")
            vars_store["_param_widgets"].append(placeholder)
            return

        next_row = 0
        for i, (key, label, ptype, default) in enumerate(schema):
            lbl = ttk.Label(frame, text=label + ":")
            lbl.grid(row=i, column=0, sticky="w", padx=(0, 4), pady=1)
            vars_store["_param_widgets"].append(lbl)

            if ptype.startswith("choice:"):
                choices = ptype.split(":", 1)[1].split(",")
                var = tk.StringVar(value=str(default))
                w = ttk.Combobox(frame, textvariable=var, values=choices,
                                 state="readonly", width=12)
            else:
                var = tk.StringVar(value=str(default))
                w = ttk.Entry(frame, textvariable=var, width=10)
            w.grid(row=i, column=1, sticky="w", pady=1)
            attach_help([lbl, w], f"spawn_{key}")
            vars_store["_param_widgets"].append(w)
            vars_store["param_vars"][key] = (var, ptype)
            # Live-update preview on edit
            var.trace_add("write", lambda *_a, vs=vars_store: self._schedule_spawn_preview(vs))
            next_row = i + 1

        # Env-driven: build refs editor under the scalar params.
        if mode == "env_driven":
            self._build_refs_editor(frame, vars_store, start_row=next_row)

    def _build_refs_editor(self, parent, vars_store, start_row):
        """Build the env_driven refs editor (list of {name, weight, transform}).

        Each row exposes:
          - Name: dropdown of currently known FG ids (project + library)
          - Weight: signed float
          - Transform: linear / exp / invert / gauss_smooth
          - Remove button (X)
        Plus an "Add ref" button below the rows.
        """
        # Header
        header = ttk.Label(parent, text="Refs (env layers):",
                          font=("TkDefaultFont", 9, "bold"))
        header.grid(row=start_row, column=0, columnspan=4,
                    sticky="w", pady=(6, 2))
        attach_help(header, "spawn_refs")
        vars_store["_param_widgets"].append(header)

        refs_frame = ttk.Frame(parent)
        refs_frame.grid(row=start_row + 1, column=0, columnspan=4,
                        sticky="w")
        vars_store["_param_widgets"].append(refs_frame)
        vars_store["refs_frame"] = refs_frame

        # Sub-header row inside refs_frame
        for col, (text, hkey) in enumerate((
                ("Name", "spawn_ref_name"), ("Weight", "spawn_ref_weight"),
                ("Transform", "spawn_ref_transform"))):
            sub = ttk.Label(refs_frame, text=text, font=("TkDefaultFont", 8))
            sub.grid(row=0, column=col, sticky="w", padx=(0, 4))
            attach_help(sub, hkey)

        add_btn = ttk.Button(parent, text="+ Add ref",
                             command=lambda vs=vars_store: self._add_ref_row(vs))
        add_btn.grid(row=start_row + 2, column=0, columnspan=2,
                     sticky="w", pady=(4, 2))
        vars_store["_param_widgets"].append(add_btn)

    def _known_fg_ids(self):
        """Return the list of FG ids known to the project, then library."""
        ids = []
        for fg in (self.project_data.get("decision_makers", []) or []):
            gid = fg.get("group_id") if isinstance(fg, dict) else None
            if gid and gid not in ids:
                ids.append(gid)
        for fg in (self.project_data.get("non_decision_makers", []) or []):
            gid = fg.get("group_id") if isinstance(fg, dict) else None
            if gid and gid not in ids:
                ids.append(gid)
        # Add any library entries not yet in the project (helps the user
        # pre-configure refs before the dependency FG is added).
        for sid in (self.global_library.get("species_definitions", {}) or {}):
            if sid not in ids:
                ids.append(sid)
        return ids

    def _add_ref_row(self, vars_store, name="", weight=1.0, transform="linear"):
        """Append a new ref row to the env_driven refs editor."""
        refs_frame = vars_store.get("refs_frame")
        if refs_frame is None or not refs_frame.winfo_exists():
            return
        rows = vars_store.setdefault("refs_rows", [])
        row_idx = len(rows) + 1  # row 0 is the header
        name_var = tk.StringVar(value=str(name))
        weight_var = tk.StringVar(value=str(weight))
        transform_var = tk.StringVar(value=str(transform))
        names = self._known_fg_ids()
        if self._stored_depth_map() is not None:
            names = ["depth"] + names      # the project's depth map (section 207)
        name_cb = ttk.Combobox(refs_frame, textvariable=name_var,
                                values=names, width=18)
        name_cb.grid(row=row_idx, column=0, sticky="w", padx=(0, 4), pady=1)
        weight_ent = ttk.Entry(refs_frame, textvariable=weight_var, width=8)
        weight_ent.grid(row=row_idx, column=1, sticky="w", padx=(0, 4), pady=1)
        transform_cb = ttk.Combobox(refs_frame, textvariable=transform_var,
                                    values=list(self.SPAWN_REF_TRANSFORMS),
                                    state="readonly", width=12)
        transform_cb.grid(row=row_idx, column=2, sticky="w", padx=(0, 4), pady=1)
        attach_help(name_cb, "spawn_ref_name")
        attach_help(weight_ent, "spawn_ref_weight")
        attach_help(transform_cb, "spawn_ref_transform")
        row_data = {
            "name_var": name_var, "weight_var": weight_var,
            "transform_var": transform_var,
            "widgets": [name_cb, weight_ent, transform_cb],
        }
        # Remove button
        def _remove(rd=row_data, vs=vars_store):
            try:
                for w in rd["widgets"]:
                    w.destroy()
                if rd.get("remove_btn") is not None:
                    rd["remove_btn"].destroy()
            except Exception:
                pass
            try:
                vs["refs_rows"].remove(rd)
            except ValueError:
                pass
            self._schedule_spawn_preview(vs)
        rm_btn = ttk.Button(refs_frame, text="X", width=2, command=_remove)
        rm_btn.grid(row=row_idx, column=3, sticky="w", pady=1)
        row_data["remove_btn"] = rm_btn
        rows.append(row_data)
        # Live preview updates
        for v in (name_var, weight_var, transform_var):
            v.trace_add("write", lambda *_a, vs=vars_store: self._schedule_spawn_preview(vs))
        self._schedule_spawn_preview(vars_store)

    def _schedule_spawn_preview(self, vars_store, delay_ms=250):
        """Debounce preview re-rendering so we don't recompute on every keystroke."""
        canvas = vars_store.get("preview_canvas")
        if canvas is None or not canvas.winfo_exists():
            return
        prev_id = vars_store.get("_preview_after_id")
        if prev_id is not None:
            try:
                canvas.after_cancel(prev_id)
            except Exception:
                pass
        vars_store["_preview_after_id"] = canvas.after(
            delay_ms, lambda: self._render_spawn_preview(vars_store))

    def _collect_spawn_dict(self, vars_store, errors=None):
        """Collect current editor state into a YAML-shaped dict.

        If ``errors`` is a list it is populated with human-readable
        descriptions of any unparseable inputs (spawn params or ref
        weights). Callers that pass a list should treat a non-empty
        result as a hard validation failure (do not silently save).
        When ``errors`` is None we preserve the legacy lenient behaviour
        for the live preview path so typing intermediate values like
        '0.' doesn't blank the canvas.
        """
        strict = errors is not None
        mode = self.SPAWN_MODE_KEYS.get(vars_store["mode_var"].get(), vars_store["mode_var"].get())
        out = {"mode": mode}
        for key, (var, ptype) in vars_store.get("param_vars", {}).items():
            raw = var.get()
            if ptype == "int":
                try:
                    out[key] = int(float(raw))
                except (TypeError, ValueError):
                    if strict and str(raw).strip() != "":
                        errors.append(
                            f"Spawn parameter '{key}' is not a valid integer: {raw!r}"
                        )
                    continue
            elif ptype == "float":
                try:
                    out[key] = float(raw)
                except (TypeError, ValueError):
                    if strict and str(raw).strip() != "":
                        errors.append(
                            f"Spawn parameter '{key}' is not a valid number: {raw!r}"
                        )
                    continue
            else:
                # choice or unknown → store as string
                if raw != "":
                    out[key] = raw
        # env_driven: serialise the refs list. Rows with empty name are
        # silently dropped; invalid weights are reported in strict mode
        # (Apply) and default to 1.0 only in lenient mode (live preview).
        if mode == "env_driven":
            refs_out = []
            for rd in vars_store.get("refs_rows", []) or []:
                name = rd["name_var"].get().strip()
                if not name:
                    continue
                raw_w = rd["weight_var"].get()
                try:
                    weight = float(raw_w)
                except (TypeError, ValueError):
                    if strict:
                        errors.append(
                            f"Ref '{name}' has an invalid weight: {raw_w!r}"
                        )
                        continue
                    weight = 1.0
                transform = rd["transform_var"].get().strip() or "linear"
                refs_out.append({"name": name, "weight": weight,
                                 "transform": transform})
            if refs_out:
                out["refs"] = refs_out
        return out

    def _get_reference_grid(self):
        """Return (W, H) reference grid from project_metadata, defaulting to 60x60."""
        try:
            w = int(self.ref_grid_w_var.get())
        except (AttributeError, TypeError, ValueError):
            w = 60
        try:
            h = int(self.ref_grid_h_var.get())
        except (AttributeError, TypeError, ValueError):
            h = 60
        if w < 3:
            w = 60
        if h < 3:
            h = 60
        return w, h

    # ------------------------------------------------------------------
    # Tick length (Section 97)
    # ------------------------------------------------------------------
    def get_tick_hours(self):
        """Committed tick length in hours.

        Reads the committed value, not the Entry: a half-typed or
        not-yet-applied edit must not change what the labels say or what
        the library is assumed to be calibrated at.
        """
        return LIBRARY_TICK_HOURS

    def _format_tick_label(self, template):
        """Expand ``{tick}`` in a label template to the tick duration."""
        return template.replace("{tick}", tick_label(self.get_tick_hours()))

    def _build_reanchor_row(self, frame, grow, kind):
        """The Re-anchor checkbox row under the Initial Total Biomass Range
        (section 274); the box edits the project's
        ``simulation_settings.warmup.reanchor`` list, not the library."""
        self._make_prop_label(frame, "Re-anchor after warm-up (back to its start total)",
                              help_key="warmup_reanchor").grid(
            row=grow, column=0, sticky="w", padx=5, pady=2)
        var = tk.BooleanVar(value=False)
        box = ttk.Checkbutton(frame, variable=var)
        box.grid(row=grow, column=1, sticky="w", padx=5, pady=2)
        attach_help(box, "warmup_reanchor")
        if not hasattr(self, "reanchor_vars"):
            self.reanchor_vars = {}
        self.reanchor_vars[kind] = var
        grow += 1
        ttk.Separator(frame, orient="horizontal").grid(
            row=grow, column=0, columnspan=2, sticky="ew", padx=4, pady=(0, 2))
        return grow + 1

    def _reanchor_ids(self):
        """The project's ``simulation_settings.warmup.reanchor`` list."""
        sim = (getattr(self, "project_data", None) or {}).get("simulation_settings")
        block = sim.get("warmup") if isinstance(sim, dict) else None
        ids = block.get("reanchor") if isinstance(block, dict) else None
        return [str(i) for i in (ids or [])]

    def _set_reanchor(self, fg_id, on):
        """Add ``fg_id`` to the reanchor list or drop it, in place (ruamel
        keeps the block's comments); an emptied list leaves the manifest.
        Returns True when the list changed."""
        if bool(on) == (fg_id in self._reanchor_ids()):
            return False
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict):
            sim = {}
            self.project_data["simulation_settings"] = sim
        block = sim.get("warmup")
        if not isinstance(block, dict):
            block = {}
            sim["warmup"] = block
        ids = block.get("reanchor")
        if not isinstance(ids, list):
            ids = []
            block["reanchor"] = ids
        if on:
            ids.append(fg_id)
        else:
            while fg_id in ids:
                ids.remove(fg_id)
            if not ids:
                block.pop("reanchor", None)
            if not block:
                sim.pop("warmup", None)
        return True

    def _spawn_mix_block(self, create=False):
        """The project's ``simulation_settings.spawn_mix`` mapping (section
        308.9), None without one unless ``create``."""
        data = getattr(self, "project_data", None)
        if data is None:
            return None
        sim = data.get("simulation_settings")
        if not isinstance(sim, dict):
            if not create:
                return None
            sim = {}
            data["simulation_settings"] = sim
        block = sim.get("spawn_mix")
        if not isinstance(block, dict):
            if not create:
                return None
            block = {}
            sim["spawn_mix"] = block
        return block

    def _drop_empty_spawn_mix(self):
        block = self._spawn_mix_block()
        if block is not None and not block.get("groups") and block.get("share") is None:
            self.project_data["simulation_settings"].pop("spawn_mix", None)

    def _spawn_random_ids(self):
        """The project's "Random choice" groups (spawn_mix.groups)."""
        block = self._spawn_mix_block() or {}
        return [str(i) for i in (block.get("groups") or [])]

    def _set_spawn_random(self, fg_id, on):
        """Add ``fg_id`` to spawn_mix.groups or drop it, in place; an
        emptied block leaves the manifest. Returns True when it changed."""
        if bool(on) == (fg_id in self._spawn_random_ids()):
            return False
        block = self._spawn_mix_block(create=True)
        ids = block.get("groups")
        if not isinstance(ids, list):
            ids = []
            block["groups"] = ids
        if on:
            ids.append(fg_id)
        else:
            while fg_id in ids:
                ids.remove(fg_id)
            if not ids:
                block.pop("groups", None)
        self._drop_empty_spawn_mix()
        return True

    def _load_spawn_mix_share(self):
        if not hasattr(self, "spawn_mix_share_var"):
            return
        share = (self._spawn_mix_block() or {}).get("share")
        try:
            self.spawn_mix_share_var.set("" if share is None else f"{float(share):g}")
        except (TypeError, ValueError):
            self.spawn_mix_share_var.set("")

    def _load_depth_observation(self):
        if not hasattr(self, "depth_obs_enabled_var"):
            return
        sim = (self.project_data or {}).get("simulation_settings") or {}
        block = sim.get("depth_observation") or {}
        self.depth_obs_enabled_var.set(bool(block.get("enabled", False)))
        observers = block.get("observers")
        self.depth_obs_observers_var.set(", ".join(observers) if isinstance(observers, list) else "")

    def _store_depth_observation(self):
        """Write Project Info's depth observation (section 311); off with no
        observers removes the block. Returns False (after an error box) when it
        is on without a depth map or names an unknown group."""
        if not hasattr(self, "depth_obs_enabled_var"):
            return True
        sim = self.project_data.setdefault("simulation_settings", {})
        enabled = bool(self.depth_obs_enabled_var.get())
        text = self.depth_obs_observers_var.get().strip()
        observers = [x.strip() for x in text.split(",") if x.strip()]
        if not enabled and not observers:
            sim.pop("depth_observation", None)
            return True
        if enabled and not sim.get("depth_map"):
            messagebox.showerror("Invalid value",
                                 "Depth observation needs a Depth map. The project was not saved.")
            return False
        known = {fg.get("group_id", fg.get("id")) for key in ("decision_makers",)
                 for fg in (self.project_data.get(key) or []) if isinstance(fg, dict)}
        known.discard(None)
        unknown = [x for x in observers if known and x not in known]
        if unknown:
            messagebox.showerror("Invalid value",
                                 f"Depth observation observers: unknown groups {unknown}. "
                                 "The project was not saved.")
            return False
        block = {"enabled": enabled}
        if observers:
            block["observers"] = observers
        sim["depth_observation"] = block
        return True

    def _load_temperature_observation(self):
        if not hasattr(self, "temp_obs_enabled_var"):
            return
        sim = (self.project_data or {}).get("simulation_settings") or {}
        block = sim.get("temperature_observation") or {}
        self.temp_obs_enabled_var.set(bool(block.get("enabled", False)))
        observers = block.get("observers")
        self.temp_obs_observers_var.set(", ".join(observers) if isinstance(observers, list) else "")

    def _store_temperature_observation(self):
        """Write Project Info's temperature observation (section 403); off
        with no observers removes the block. Returns False (after an error
        box) when it is on without the water temperature, names an unknown
        group, or a group without a temperature layer."""
        if not hasattr(self, "temp_obs_enabled_var"):
            return True
        sim = self.project_data.setdefault("simulation_settings", {})
        enabled = bool(self.temp_obs_enabled_var.get())
        text = self.temp_obs_observers_var.get().strip()
        observers = [x.strip() for x in text.split(",") if x.strip()]
        if not enabled and not observers:
            sim.pop("temperature_observation", None)
            return True
        temp = sim.get("temperature") or {}
        if enabled and not temp.get("enabled", False):
            messagebox.showerror("Invalid value",
                                 "Temperature observation needs the Water temperature block on. "
                                 "The project was not saved.")
            return False
        known = {fg.get("group_id", fg.get("id")) for key in ("decision_makers",)
                 for fg in (self.project_data.get(key) or []) if isinstance(fg, dict)}
        known.discard(None)
        unknown = [x for x in observers if known and x not in known]
        layered = set((temp.get("group_layers") or {}))
        no_layer = [x for x in observers if x not in unknown and layered and x not in layered]
        if unknown or no_layer:
            what = (f"unknown groups {unknown}" if unknown
                    else f"groups without a temperature layer {no_layer}")
            messagebox.showerror("Invalid value",
                                 f"Temperature observation observers: {what}. "
                                 "The project was not saved.")
            return False
        block = {"enabled": enabled}
        if observers:
            block["observers"] = observers
        sim["temperature_observation"] = block
        return True

    def _store_spawn_mix_share(self):
        """Write Project Info's random spawn share; empty removes it.
        Returns False (after an error box) on an invalid value."""
        if not hasattr(self, "spawn_mix_share_var"):
            return True
        text = self.spawn_mix_share_var.get().strip()
        if not text:
            block = self._spawn_mix_block()
            if block is not None:
                block.pop("share", None)
                self._drop_empty_spawn_mix()
            return True
        try:
            share = float(text)
        except ValueError:
            share = float("nan")
        if not 0.0 <= share <= 1.0:
            messagebox.showerror("Invalid value",
                                 "Random spawn share: a number from 0 to 1 (or empty). "
                                 "The project was not saved.")
            return False
        self._spawn_mix_block(create=True)["share"] = share
        return True

    def _make_prop_label(self, parent, template, help_key=None):
        """Create an FG-editor property label, tick-aware if templated."""
        widget = ttk.Label(parent, text=self._format_tick_label(template))
        if "{tick}" in template:
            self._tick_label_widgets.append((widget, template))
        if help_key is not None:
            attach_help(widget, help_key)
        return widget

    def _refresh_tick_labels(self):
        """Re-render everything that depends on the tick length.

        The labels that embed ``{tick}``, and the movement-speed input
        range, which is a per-tick distance and therefore moves with the
        tick exactly as its values do (section 105). Every caller that
        changes the committed tick length already goes through here.
        """
        survivors = []
        for widget, template in self._tick_label_widgets:
            try:
                if not widget.winfo_exists():
                    continue
                widget.configure(text=self._format_tick_label(template))
            except Exception:
                continue
            survivors.append((widget, template))
        self._tick_label_widgets = survivors

    def _library_species(self):
        return self.global_library.setdefault("species_definitions", {})

    def _spawn_owner_fg(self, vars_store):
        """The FG id whose spawn editor ``vars_store`` is, or None."""
        kind = vars_store.get("_owner_kind")
        if kind not in ("dm_fg", "ndm_fg"):
            return None
        category = "decision_makers" if kind == "dm_fg" else "non_decision_makers"
        listbox = self._listbox_for(category)
        sel = listbox.curselection() if listbox is not None else ()
        fgs = self.project_data.get(category, []) or []
        if not sel or sel[0] >= len(fgs):
            return None
        return fgs[sel[0]].get("group_id")

    def _preview_depth_field(self, grid_size):
        """The project's depth map on ``grid_size`` (m), or None."""
        from lib.world import habitat
        try:
            return habitat.load_depth_map(self.project_data, self.project_path, grid_size)
        except Exception:
            return None

    def _preview_equilibrium(self, vars_store, grid_size):
        """B*(c) of the spawn editor's group for the preview, or None.

        Uses the Capacity by Depth rows as typed (when they parse), the
        project's depth map and baseline impact maps, and the checked
        predation pairs of the active project groups."""
        from lib.world import habitat
        fid = self._spawn_owner_fg(vars_store)
        species = self._merged_species_defs()    # section 375: with the site values
        if not fid or fid not in species:
            return None
        spec = dict(species[fid])
        if vars_store is getattr(self, "ndm_spawn_vars", None):
            table, error = self._collect_capacity_table()
            if not error:
                if table is None:
                    spec.pop(habitat.CAPACITY_TABLE_KEY, None)
                else:
                    spec[habitat.CAPACITY_TABLE_KEY] = table
        library = {"species_definitions": dict(species, **{fid: spec}),
                   "interaction_definitions":
                       (self.global_library or {}).get("interaction_definitions") or {}}
        active = list(dict.fromkeys(list(self._active_project_fg_ids()) + [fid]))
        try:
            _depth, maps = habitat.build(
                self.project_data, self.project_path, library, grid_size, active,
                overrides={fid: {"spawn": {"mode": habitat.SPAWN_MODE}}})
        except Exception:
            return None
        return (maps.get(fid) or {}).get("equilibrium")

    def _render_spawn_preview(self, vars_store):
        """Compute weights via lib.spawn.make_weights and draw on the preview canvas."""
        canvas = vars_store.get("preview_canvas")
        if canvas is None or not canvas.winfo_exists():
            return
        try:
            import os, sys
            # Ensure project root is on sys.path so `lib.spawn` is importable
            # regardless of cwd (fgconfig.py may run from fgconfig/ or root).
            _here = os.path.dirname(os.path.abspath(__file__))
            _root = os.path.dirname(_here)
            if _root not in sys.path:
                sys.path.insert(0, _root)
            import numpy as np
            from lib.spawn import make_weights
            from lib.spawn.strategies import StrategySpec
        except Exception as exc:
            canvas.delete("all")
            canvas.create_text(60, 60, text=f"preview error\n{type(exc).__name__}: {str(exc)[:30]}",
                               fill="#cccccc", font=("TkDefaultFont", 7),
                               justify="center")
            return

        ref_w, ref_h = self._get_reference_grid()
        spec_dict = self._collect_spawn_dict(vars_store)
        try:
            spec = StrategySpec.from_dict(spec_dict)
            ctx = {"biomass_scale": 1.0}
            # For env_driven previews: synthesize a smooth dummy field for
            # every referenced FG so the user can visualise how the chosen
            # refs/weights/transforms shape the resulting distribution. Each
            # ref name gets a distinct Perlin-style pattern (seeded by the
            # hash of the name) so different refs are clearly visible.
            if spec_dict.get("mode") == "env_driven" and spec_dict.get("refs"):
                from lib.spawn.strategies import _gaussian_random_field
                env_fields_preview = {}
                for r in spec_dict.get("refs", []):
                    nm = r.get("name") if isinstance(r, dict) else None
                    if not nm:
                        continue
                    if nm == "depth":
                        # The project's real depth map (section 207).
                        depth = self._preview_depth_field((ref_h, ref_w))
                        if depth is not None:
                            env_fields_preview[nm] = depth
                            continue
                    seed = (abs(hash(nm)) & 0x7FFFFFFF) or 1
                    env_fields_preview[nm] = _gaussian_random_field(
                        ref_h, ref_w, scale=12.0, octaves=4,
                        persistence=0.5, lacunarity=2.0, seed=seed)
                ctx["env_fields"] = env_fields_preview
            if spec_dict.get("mode") == "equilibrium":
                # Today's B* of the group on the depth map and the baseline
                # impact maps, as the loader computes it (section 207).
                eq = self._preview_equilibrium(vars_store, (ref_h, ref_w))
                if eq is not None:
                    ctx["equilibrium"] = eq
            weights = make_weights(spec, (ref_h, ref_w), project_seed=0, context=ctx)
        except Exception as exc:
            canvas.delete("all")
            canvas.create_text(60, 60,
                               text=f"{type(exc).__name__}\n{str(exc)[:40]}",
                               fill="#ffaaaa", font=("TkDefaultFont", 7),
                               justify="center")
            return

        # Normalize to [0,1] for grayscale rendering
        w_max = float(weights.max()) if weights.size else 0.0
        if w_max <= 0:
            norm = np.zeros_like(weights, dtype=float)
        else:
            norm = weights / w_max

        # Build a 120x120 PhotoImage by nearest-neighbour upscaling
        out_size = 120
        H, W = norm.shape
        # Build PPM (P6) header + bytes — fastest reliable Tk image format
        scale_x = W / out_size
        scale_y = H / out_size
        # Vectorized resample
        xs = (np.arange(out_size) * scale_x).astype(int).clip(0, W - 1)
        ys = (np.arange(out_size) * scale_y).astype(int).clip(0, H - 1)
        resampled = norm[ys[:, None], xs[None, :]]
        # Apply a simple viridis-like colormap (dark blue → green → yellow)
        r = np.clip(resampled * 1.4 - 0.4, 0, 1)
        g = np.clip(resampled * 1.2, 0, 1)
        b = np.clip(0.6 - resampled * 0.6 + 0.2, 0, 1)
        rgb = (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)
        header = f"P6 {out_size} {out_size} 255 ".encode("ascii")
        ppm = header + rgb.tobytes()
        try:
            img = tk.PhotoImage(data=ppm, format="PPM")
        except tk.TclError:
            # Fallback: tiny fallback message if Tk lacks PPM support
            canvas.delete("all")
            canvas.create_text(60, 60, text="PPM unsupported",
                               fill="#cccccc", font=("TkDefaultFont", 7))
            return
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=img)
        vars_store["_preview_image"] = img  # keep ref alive

    def _populate_spawn_editor(self, vars_store, spawn_cfg):
        """Populate the spawn editor from a YAML-shaped spawn dict."""
        if not isinstance(spawn_cfg, dict):
            spawn_cfg = {}
        mode = spawn_cfg.get("mode", "uniform")
        if mode not in self.SPAWN_MODES:
            mode = "uniform"
        # Setting mode_var triggers _rebuild_spawn_params via trace
        vars_store["mode_var"].set(self.SPAWN_MODE_LABELS[mode])
        # After rebuild, fill in any matching params
        for key, (var, ptype) in vars_store.get("param_vars", {}).items():
            if key in spawn_cfg:
                var.set(str(spawn_cfg[key]))
        # env_driven: rebuild refs rows from YAML list
        if mode == "env_driven":
            refs = spawn_cfg.get("refs") or []
            for ref in refs:
                if not isinstance(ref, dict):
                    continue
                name = ref.get("name", "")
                weight = ref.get("weight", 1.0)
                transform = ref.get("transform", "linear")
                self._add_ref_row(vars_store, name=name, weight=weight,
                                  transform=transform)
        self._schedule_spawn_preview(vars_store, delay_ms=50)
        # Refresh the Templates dropdown for the (newly selected) owner.
        self._refresh_spawn_template_list(vars_store)

    # ------------------------------------------------------------------
    # Spawn templates (global, per-mode)
    # ------------------------------------------------------------------
    # Templates are stored globally in the project file at the top level
    # under ``spawn_templates``, keyed by spawn mode
    # (uniform / perlin / colony / env_driven), then by user-chosen name.
    # The value is the spawn parameter dict (without the ``mode`` key,
    # which is implied by the parent key). Example::
    #
    #     spawn_templates:
    #       perlin:
    #         coastal: {scale: 12.0, octaves: 4, persistence: 0.5, ...}
    #       colony:
    #         five_blobs: {n_colonies: 5, sigma_cells: 8.0, ...}
    #
    # Templates are shared across all FGs and impacts. Only templates
    # saved under the currently-selected Mode appear in the Templates
    # dropdown.

    def _get_spawn_templates_dict(self, create=False):
        """Return the global ``project_data['spawn_templates']`` dict, or {}.

        When ``create`` is True, the key is added to ``project_data``
        if missing.
        """
        if not isinstance(getattr(self, "project_data", None), dict):
            return {}
        tpl = self.project_data.get("spawn_templates")
        if not isinstance(tpl, dict):
            if create:
                tpl = {}
                self.project_data["spawn_templates"] = tpl
            else:
                return {}
        return tpl

    def _refresh_spawn_template_list(self, vars_store):
        """Repopulate the Templates dropdown for the current owner+mode."""
        cb = vars_store.get("template_cb")
        var = vars_store.get("template_var")
        if cb is None or var is None:
            return
        try:
            if not cb.winfo_exists():
                return
        except Exception:
            return
        mode = self.SPAWN_MODE_KEYS.get(
            vars_store["mode_var"].get(), vars_store["mode_var"].get())
        names = []
        tpl_root = self._get_spawn_templates_dict()
        mode_tpls = tpl_root.get(mode)
        if isinstance(mode_tpls, dict):
            names = sorted(mode_tpls.keys())
        try:
            cb.configure(values=names)
        except Exception:
            pass
        # Clear current selection — picking a template is an explicit
        # user action; we never auto-apply on refresh.
        var.set("")

    def _on_save_spawn_template(self, vars_store):
        """Save the current GUI spawn settings as a named template."""
        mode = self.SPAWN_MODE_KEYS.get(
            vars_store["mode_var"].get(), vars_store["mode_var"].get())
        # Use strict mode so invalid GUI values surface as an error
        # instead of being silently dropped from the saved template.
        errors = []
        spec = self._collect_spawn_dict(vars_store, errors=errors)
        if errors:
            messagebox.showerror(
                "Invalid spawn settings",
                "Cannot save template — the spawn editor has invalid values:\n\n  - "
                + "\n  - ".join(errors))
            return
        # The mode is implied by the parent dict key; strip it from the
        # stored payload to keep YAML diffs clean.
        spec.pop("mode", None)

        # Ask for a name. Pre-fill with the current dropdown value if any.
        from tkinter import simpledialog
        current = vars_store["template_var"].get().strip()
        name = simpledialog.askstring(
            "Save template",
            f"Template name (mode={mode}):",
            initialvalue=current,
            parent=self.root if hasattr(self, "root") else None)
        if name is None:
            return
        name = name.strip()
        if not name:
            messagebox.showwarning("Empty name",
                                   "Template name cannot be empty.")
            return

        tpl_root = self._get_spawn_templates_dict(create=True)
        mode_tpls = tpl_root.get(mode)
        if not isinstance(mode_tpls, dict):
            mode_tpls = {}
            tpl_root[mode] = mode_tpls
        if name in mode_tpls:
            if not messagebox.askyesno(
                    "Overwrite template",
                    f"A template named '{name}' already exists for mode "
                    f"'{mode}'. Overwrite?"):
                return
        mode_tpls[name] = spec
        self._mark_dirty()
        self._refresh_spawn_template_list(vars_store)
        try:
            vars_store["template_var"].set(name)
        except Exception:
            pass

    def _on_delete_spawn_template(self, vars_store):
        """Delete the currently-selected global template."""
        name = vars_store["template_var"].get().strip()
        if not name:
            messagebox.showinfo(
                "No template selected",
                "Pick a template from the dropdown before deleting.")
            return
        mode = self.SPAWN_MODE_KEYS.get(
            vars_store["mode_var"].get(), vars_store["mode_var"].get())
        tpl_root = self._get_spawn_templates_dict()
        mode_tpls = tpl_root.get(mode) if isinstance(tpl_root, dict) else None
        if not isinstance(mode_tpls, dict) or name not in mode_tpls:
            return
        if not messagebox.askyesno(
                "Delete template",
                f"Delete template '{name}' (mode={mode})?"):
            return
        del mode_tpls[name]
        # Clean up empty containers so YAML stays tidy.
        if not mode_tpls:
            tpl_root.pop(mode, None)
        if isinstance(tpl_root, dict) and not tpl_root:
            self.project_data.pop("spawn_templates", None)
        self._mark_dirty()
        self._refresh_spawn_template_list(vars_store)

    def _on_apply_spawn_template(self, vars_store, name):
        """Apply the named template's values to the editor (GUI only).

        The user must still click ``Apply Changes`` to persist the
        values onto the FG / impact's own ``spawn`` block.
        """
        mode = self.SPAWN_MODE_KEYS.get(
            vars_store["mode_var"].get(), vars_store["mode_var"].get())
        tpl_root = self._get_spawn_templates_dict()
        mode_tpls = tpl_root.get(mode) if isinstance(tpl_root, dict) else None
        if not isinstance(mode_tpls, dict):
            return
        spec = mode_tpls.get(name)
        if not isinstance(spec, dict):
            return
        # Reconstruct a full spawn dict (mode is implied by the parent key).
        full = {"mode": mode}
        full.update(spec)
        # _populate_spawn_editor will set mode_var (no-op here, same mode)
        # and refresh params / preview / template list. To preserve the
        # current selection in the dropdown, restore template_var after.
        self._populate_spawn_editor(vars_store, full)
        try:
            vars_store["template_var"].set(name)
        except Exception:
            pass

    def _read_initial_biomass_range(self, fg_entry, fg_id):
        """Read (min, max) initial biomass for a project FG entry.

        The range is stored per-project on the FG entry as
        ``initial_biomass_min``/``initial_biomass_max``. The library no longer
        provides defaults.
        Returns (min_or_None, max_or_None) as ints (or None when unset/invalid).
        """
        def _coerce_int(v):
            if v is None or v == "":
                return None
            try:
                iv = int(round(float(v)))
                return iv if iv >= 0 else None
            except (TypeError, ValueError):
                return None

        if isinstance(fg_entry, dict):
            mn = _coerce_int(fg_entry.get("initial_biomass_min"))
            mx = _coerce_int(fg_entry.get("initial_biomass_max"))
            if mn is not None or mx is not None:
                return mn, mx
        return None, None

    def _bind_slider_entry(self, var, slider, bounds, is_int=False):
        """Two-way binding between a tk.StringVar (Entry) and a ttk.Scale.

        Updates the slider position when the Entry changes (if the value
        parses and falls within the range), and writes back to the Entry
        when the slider is dragged. Live in-range validation already
        happens on the Entry side; this method only mirrors values.

        ``bounds`` is the MUTABLE ``{"lo", "hi"}`` dict the row owns, not
        two numbers: a range can change while the editor is open (see
        ``_set_ranged_row_range``) and re-binding would stack a second
        trace on the same variable.
        """
        state = {"sync": False}

        def _entry_to_slider(*_a):
            if state["sync"]:
                return
            raw = var.get()
            try:
                v = float(raw)
            except (TypeError, ValueError):
                return
            if v < bounds["lo"] or v > bounds["hi"]:
                return
            state["sync"] = True
            try:
                slider.set(v)
            finally:
                state["sync"] = False

        def _slider_to_entry(val):
            if state["sync"]:
                return
            try:
                v = float(val)
            except (TypeError, ValueError):
                return
            if is_int:
                v = int(round(v))
                txt = str(v)
            else:
                # Render with reasonable precision; %g trims trailing zeros.
                txt = f"{v:.4g}"
            state["sync"] = True
            try:
                var.set(txt)
            finally:
                state["sync"] = False

        var.trace_add("write", _entry_to_slider)
        slider.configure(command=_slider_to_entry)
        # Initial sync (if var already holds a value).
        _entry_to_slider()

    @staticmethod
    def _range_label(lo, hi):
        """The "[lo, hi]" hint beside an Entry.

        ``%g`` would render a rescaled movement-speed ceiling as
        0.166667; three significant figures is enough for a hint and
        keeps the label inside its fixed-width slot.
        """
        def _fmt(v):
            v = float(v)
            if v == int(v):
                return f"{int(v)}"
            return f"{v:.3g}"
        return f"[{_fmt(lo)}, {_fmt(hi)}]"

    def _set_ranged_row_range(self, key, lo, hi):
        """Change a registered row's range in place.

        Mutates the bounds dict the validator and the slider binding
        read, so neither is re-registered; updates the hint label and
        the slider's end points. A value already in the Entry is left
        alone - on a tick-length change the library has just been
        rescaled and on_fg_select reloads it anyway.
        """
        row = self._ranged_rows.get(key)
        if row is None:
            return
        row["bounds"]["lo"] = float(lo)
        row["bounds"]["hi"] = float(hi)
        try:
            row["label"].configure(text=self._range_label(lo, hi))
            row["scale"].configure(from_=float(lo), to=float(hi))
        except Exception as e:
            print(f"[fgconfig] range refresh for {key} failed: {e!r}")

    def _build_ranged_entry(self, parent, row, lo, hi, is_int=None, key=None,
                            help_key=None):
        """Build a [lo, hi] range label + Entry + slider triple in column 1.

        Returns the tk.StringVar bound to the Entry (kept as StringVar so
        the existing apply_fg_changes / on_fg_select code paths continue
        to read/write it untouched). Live validation rejects typed values
        outside [lo, hi]; the slider is kept in sync both directions.
        """
        container = ttk.Frame(parent)
        container.grid(row=row, column=1, sticky="ew", padx=5, pady=2)
        container.columnconfigure(1, weight=1)
        return self._build_inline_ranged_entry(container, lo, hi,
                                               pack=False, width=12,
                                               is_int=is_int, key=key,
                                               help_key=help_key)

    def _effective_current_response(self, config, is_dm):
        """The external-force share a library entry actually means.

        A MISSING key is not 0: ``FunctionalGroup`` defaults it to 1.0
        for a non decision maker and 0.0 for a decision maker, which is
        the rule that predated the per-group parameter. Resolving it
        here means the editor shows what the tick will do, and - more
        importantly - that applying unrelated changes to an older
        library entry cannot silently write an empty field back as 0
        and anchor a group that had been drifting all along.
        """
        raw = config.get("current_response")
        if raw in (None, ""):
            raw = 0.0 if is_dm else 1.0
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        return max(0.0, min(1.0, value))

    def _link_minmax(self, min_var, max_var):
        """Enforce min <= max across two StringVars on every write.

        Uses ``trace_add('write', ...)`` to clamp the offending side once
        a constraint violation appears. This complements the per-field
        live validation (which only sees its own field's proposed value).
        """
        state = {"sync": False}

        def _as_f(s):
            try:
                return float(s)
            except (ValueError, TypeError):
                return None

        def _on_min(*_a):
            if state["sync"]:
                return
            lo = _as_f(min_var.get())
            hi = _as_f(max_var.get())
            if lo is not None and hi is not None and lo > hi:
                state["sync"] = True
                try:
                    max_var.set(min_var.get())
                finally:
                    state["sync"] = False

        def _on_max(*_a):
            if state["sync"]:
                return
            lo = _as_f(min_var.get())
            hi = _as_f(max_var.get())
            if lo is not None and hi is not None and hi < lo:
                state["sync"] = True
                try:
                    min_var.set(max_var.get())
                finally:
                    state["sync"] = False

        min_var.trace_add("write", _on_min)
        max_var.trace_add("write", _on_max)

    def _build_inline_ranged_entry(self, container, lo, hi, *,
                                   pack=True, width=12, is_int=None,
                                   key=None, help_key=None):
        """Place a [lo, hi] label + Entry + slider into ``container``.

        ``pack=True`` uses .pack() (for the Action Costs row that itself
        uses pack), ``pack=False`` uses .grid() (for the multi-row FG
        editor where the outer container has columnconfigure).
        ``key`` registers the row in ``self._ranged_rows`` so its range
        can be changed later; see ``_set_ranged_row_range``.
        ``help_key`` binds that field's hover help to the range label,
        the Entry and the slider.

        Returns the tk.StringVar bound to the Entry.
        """
        var = tk.StringVar()
        bounds = {"lo": float(lo), "hi": float(hi)}

        def _validate(proposed):
            if proposed in ("", ".", "-", "-.", "+", "+."):
                return True
            try:
                v = float(proposed)
            except ValueError:
                return False
            return bounds["lo"] <= v <= bounds["hi"]

        vcmd = (container.register(_validate), "%P")

        # Right-align the range label inside a fixed-width slot so that
        # the Entry columns line up across rows regardless of how wide the
        # "[lo, hi]" text is.
        lbl = ttk.Label(container, text=self._range_label(lo, hi),
                        foreground="#666666", anchor="e", width=16)
        ent = ttk.Entry(container, textvariable=var, width=width,
                        validate="key", validatecommand=vcmd)
        scl = ttk.Scale(container, from_=lo, to=hi,
                        orient="horizontal", length=140)

        if pack:
            lbl.pack(side="left", padx=(0, 4))
            ent.pack(side="left", padx=(0, 4))
            scl.pack(side="left", padx=(0, 10))
        else:
            lbl.grid(row=0, column=0, sticky="e", padx=(0, 4))
            ent.grid(row=0, column=1, sticky="ew", padx=(0, 4))
            scl.grid(row=0, column=2, sticky="ew", padx=(0, 4))
            container.columnconfigure(2, weight=2)

        # Use integer-rounding either when explicitly requested, or as a
        # fallback heuristic for wide integer ranges (e.g. action costs).
        if is_int is None:
            is_int_range = (lo == int(lo) and hi == int(hi) and (hi - lo) >= 1.0
                            and hi >= 10)
        else:
            is_int_range = bool(is_int)
        self._bind_slider_entry(var, scl, bounds, is_int=is_int_range)
        if help_key is not None:
            attach_help([lbl, ent, scl], help_key)
        if key is not None:
            self._ranged_rows[key] = {
                "bounds": bounds, "label": lbl, "scale": scl, "var": var,
                "entry": ent}
        return var

    def _build_value_range_row(self, parent, row, help_key=None):
        """Build a Min/Max entry pair (side by side) for an impact value range.

        Accepts non-negative floats; live validation forbids typing a max
        smaller than the current min (and vice versa). Empty values are
        allowed during editing. Returns (min_var, max_var).
        """
        container = ttk.Frame(parent)
        container.grid(row=row, column=1, sticky="w", padx=5, pady=2)

        min_var = tk.StringVar()
        max_var = tk.StringVar()

        def _is_nonneg_float(s):
            if s == "":
                return True
            try:
                return float(s) >= 0
            except ValueError:
                return False

        def _as_f(s):
            try:
                return float(s)
            except (ValueError, TypeError):
                return None

        def _validate_min(proposed):
            if not _is_nonneg_float(proposed):
                return False
            if proposed == "":
                return True
            cur_max = _as_f(max_var.get())
            if cur_max is not None and float(proposed) > cur_max:
                return False
            return True

        def _validate_max(proposed):
            if not _is_nonneg_float(proposed):
                return False
            if proposed == "":
                return True
            cur_min = _as_f(min_var.get())
            if cur_min is not None and float(proposed) < cur_min:
                return False
            return True

        vcmd_min = (parent.register(_validate_min), "%P")
        vcmd_max = (parent.register(_validate_max), "%P")

        ttk.Label(container, text="Min:").pack(side="left", padx=(0, 2))
        min_entry = ttk.Entry(container, textvariable=min_var, width=10,
                              validate="key", validatecommand=vcmd_min)
        min_entry.pack(side="left", padx=(0, 8))
        ttk.Label(container, text="Max:").pack(side="left", padx=(0, 2))
        max_entry = ttk.Entry(container, textvariable=max_var, width=10,
                              validate="key", validatecommand=vcmd_max)
        max_entry.pack(side="left")
        if help_key is not None:
            attach_help([min_entry, max_entry], help_key)
        return min_var, max_var

    def _sync_impact_spawn_visibility(self):
        """Show the Spawn Strategy frame iff training spawns the field:
        the impact is observable and has no baseline map (section 161).

        Other impacts are zero-filled at training time, and a baseline map
        replaces the spawned field, so the spawn-strategy parameters would
        have no effect — we hide the whole LabelFrame to make this clear.
        """
        if not hasattr(self, 'impact_spawn_frame'):
            return
        entry = self._selected_impact_entry() or {}
        try:
            if (bool(self.impact_observable_var.get())
                    and (not entry.get('baseline_map')
                         or entry.get('baseline_map_muted'))):
                self.impact_spawn_frame.grid()
            else:
                self.impact_spawn_frame.grid_remove()
        except tk.TclError:
            pass

    def _on_impact_observable_toggled(self):
        """Checkbox callback: toggle Spawn-Strategy visibility live."""
        self._sync_impact_spawn_visibility()

    def _set_impact_editor_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        # Recursively walk the editor frame and disable inputs/buttons.
        def _walk(w):
            for c in w.winfo_children():
                try:
                    c.configure(state=state)
                except tk.TclError:
                    pass
                _walk(c)
        _walk(self.impact_editor_frame)

    def _selected_impact_entry(self):
        """Return the impact_variables entry currently selected, or None."""
        try:
            sel = self.impact_listbox.curselection()
        except tk.TclError:
            return None
        if not sel:
            return None
        idx = sel[0]
        ivs = self.project_data.get('impact_variables', []) or []
        if idx >= len(ivs):
            return None
        return ivs[idx]

    def on_impact_select(self):
        entry = self._selected_impact_entry()
        if entry is None:
            self.impact_editor_label_var.set("(no impact selected)")
            self.impact_value_min_var.set("")
            self.impact_value_max_var.set("")
            self._set_impact_editor_enabled(False)
            return
        impact_id = entry.get('impact_id', '')
        display = self.global_library.get("impact_definitions", {}).get(
            impact_id, {}).get("display_name", impact_id)
        unit = self._impact_unit(impact_id)
        title = f"Impact Editor — {display} ({unit})"
        if entry.get('muted'):
            title += " — MUTED"
        self.impact_editor_label_var.set(title)

        def _fmt(v):
            if v is None or v == "":
                return ""
            try:
                f = float(v)
            except (TypeError, ValueError):
                return ""
            return ("%g" % f)

        self.impact_value_min_var.set(_fmt(entry.get('value_min')))
        self.impact_value_max_var.set(_fmt(entry.get('value_max')))
        self.impact_observable_var.set(bool(entry.get('observable', False)))
        by = entry.get('observed_by')
        self.impact_observed_by_var.set(", ".join([by] if isinstance(by, str) else (by or [])))
        self._update_baseline_map_view(entry)
        # Populate the spawn-strategy editor from the impact's spawn block
        # (project override). Missing/invalid blocks fall back to uniform.
        spawn_cfg = entry.get('spawn') if isinstance(entry, dict) else None
        self._populate_spawn_editor(self.impact_spawn_vars,
                                    spawn_cfg if isinstance(spawn_cfg, dict) else {})
        # Show/hide the Spawn Strategy frame based on the observable flag.
        self._sync_impact_spawn_visibility()
        self._set_impact_editor_enabled(not entry.get('muted'))
        self._sync_baseline_mute_widget(entry)

    def apply_impact_changes(self):
        entry = self._selected_impact_entry()
        if entry is None:
            return
        if entry.get('muted'):
            messagebox.showinfo("Muted",
                                "This impact is muted. Unmute it before editing.")
            return
        mn_s = self.impact_value_min_var.get().strip()
        mx_s = self.impact_value_max_var.get().strip()
        if mn_s == "" or mx_s == "":
            messagebox.showwarning("Missing value",
                                   "Both Min and Max must be set.")
            return
        try:
            mn = float(mn_s)
            mx = float(mx_s)
        except ValueError:
            messagebox.showwarning("Invalid value",
                                   "Min and Max must be non-negative numbers.")
            return
        if mn < 0 or mx < 0 or mx < mn:
            messagebox.showwarning("Invalid range",
                                   "Require 0 <= Min <= Max.")
            return
        new_observable = bool(self.impact_observable_var.get())
        old_observable = bool(entry.get('observable', False))
        if new_observable != old_observable:
            display = self.global_library.get("impact_definitions", {}).get(
                entry.get('impact_id', ''), {}).get(
                    "display_name", entry.get('impact_id', ''))
            action = "added to" if new_observable else "removed from"
            messagebox.showinfo(
                "Observation data changed",
                f"'{display}' will be {action} the policy network's "
                f"observation input. This changes the input layer width of "
                f"every decision-maker policy network, so existing "
                f"checkpoints become incompatible and the policies must be "
                f"retrained from scratch. Save the project for the change "
                f"to take effect.")
        # Collect the spawn-strategy block strictly so unparseable entries
        # abort Apply (mirrors the per-FG spawn editor behaviour). The
        # block is only persisted for non-uniform modes or when explicit
        # parameters are present; uniform with no params is the default
        # and is omitted to keep YAML diffs minimal.
        spawn_errors = []
        spawn_dict = self._collect_spawn_dict(self.impact_spawn_vars,
                                              errors=spawn_errors)
        if spawn_errors:
            messagebox.showerror(
                "Invalid spawn parameters",
                "Could not apply impact changes:\n\n" + "\n".join(spawn_errors))
            return

        # Section 300: observed_by, refused as the loader refuses it.
        from lib.config.config_loader import impact_observed_by
        by_ids = [x.strip() for x in self.impact_observed_by_var.get().split(",") if x.strip()]
        trial = dict(entry, observable=new_observable)
        if by_ids:
            trial['observed_by'] = by_ids
        else:
            trial.pop('observed_by', None)
        try:
            impact_observed_by(dict(self.project_data, impact_variables=[trial]))
        except ValueError as exc:
            messagebox.showerror("Invalid Observed by", str(exc))
            return

        entry['value_min'] = mn
        entry['value_max'] = mx
        if new_observable:
            entry['observable'] = True
        else:
            entry.pop('observable', None)
        if by_ids:
            entry['observed_by'] = by_ids
        else:
            entry.pop('observed_by', None)
        # Persist spawn block. Drop the entry entirely when the mode is
        # uniform with no extra params (legacy i.i.d. uniform sampling).
        if isinstance(spawn_dict, dict) and spawn_dict:
            mode = spawn_dict.get('mode', 'uniform')
            extra_keys = [k for k in spawn_dict.keys() if k != 'mode']
            if mode == 'uniform' and not extra_keys:
                entry.pop('spawn', None)
            else:
                entry['spawn'] = spawn_dict
        else:
            entry.pop('spawn', None)
        self._mark_dirty()
        # Refresh the listbox so the [observable] suffix tracks the
        # checkbox state. Preserve the current selection so the editor
        # doesn't deselect on Apply.
        try:
            sel = self.impact_listbox.curselection()
            self.update_impact_list()
            if sel:
                self.impact_listbox.selection_clear(0, "end")
                self.impact_listbox.selection_set(sel[0])
                self.impact_listbox.activate(sel[0])
                self.on_impact_select()
        except tk.TclError:
            pass

    def setup_matrix_tab(self):
        # Scrollable container for FG Interactions tab
        self.matrix_canvas = tk.Canvas(self.matrix_tab)
        self.matrix_scrollbar = ttk.Scrollbar(self.matrix_tab, orient="vertical", command=self.matrix_canvas.yview)
        self.matrix_container = ttk.Frame(self.matrix_canvas)

        self.matrix_container.bind(
            "<Configure>",
            lambda e: self.matrix_canvas.configure(
                scrollregion=self.matrix_canvas.bbox("all")
            )
        )

        self.matrix_canvas.create_window((0, 0), window=self.matrix_container, anchor="nw")
        self.matrix_hscrollbar = ttk.Scrollbar(self.matrix_tab, orient="horizontal", command=self.matrix_canvas.xview)
        self.matrix_canvas.configure(
            yscrollcommand=self.matrix_scrollbar.set,
            xscrollcommand=self.matrix_hscrollbar.set,
        )

        self.matrix_hscrollbar.pack(side="bottom", fill="x")
        self.matrix_scrollbar.pack(side="right", fill="y")
        self.matrix_canvas.pack(side="left", expand=True, fill="both")

        # Scrollable container for Impact Interactions tab
        self.impact_canvas = tk.Canvas(self.impact_tab)
        self.impact_scrollbar = ttk.Scrollbar(self.impact_tab, orient="vertical", command=self.impact_canvas.yview)
        self.impact_container = ttk.Frame(self.impact_canvas)

        self.impact_container.bind(
            "<Configure>",
            lambda e: self.impact_canvas.configure(
                scrollregion=self.impact_canvas.bbox("all")
            )
        )

        self.impact_canvas.create_window((0, 0), window=self.impact_container, anchor="nw")
        self.impact_hscrollbar = ttk.Scrollbar(self.impact_tab, orient="horizontal", command=self.impact_canvas.xview)
        self.impact_canvas.configure(
            yscrollcommand=self.impact_scrollbar.set,
            xscrollcommand=self.impact_hscrollbar.set,
        )

        self.impact_hscrollbar.pack(side="bottom", fill="x")
        self.impact_scrollbar.pack(side="right", fill="y")
        self.impact_canvas.pack(side="left", expand=True, fill="both")

        # Bind mouse wheel scrolling (vertical) and Shift+wheel (horizontal)
        self.matrix_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.matrix_canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.matrix_canvas.bind_all("<Button-5>", self._on_mousewheel)
        self.matrix_canvas.bind_all("<Shift-MouseWheel>", self._on_shift_mousewheel)
        self.matrix_canvas.bind_all("<Shift-Button-4>", self._on_shift_mousewheel)
        self.matrix_canvas.bind_all("<Shift-Button-5>", self._on_shift_mousewheel)
        
        self.refresh_matrix()

    def setup_inference_tab(self):
        """Build the Inference tab: per-FG fixed initial biomass (ton) used by inference.py."""
        self.inference_canvas = tk.Canvas(self.inference_tab, highlightthickness=0)
        self.inference_vscroll = ttk.Scrollbar(self.inference_tab, orient="vertical",
                                               command=self.inference_canvas.yview)
        self.inference_inner = ttk.Frame(self.inference_canvas)
        self.inference_inner.bind(
            "<Configure>",
            lambda e: self.inference_canvas.configure(scrollregion=self.inference_canvas.bbox("all"))
        )
        self.inference_canvas.create_window((0, 0), window=self.inference_inner, anchor="nw")
        self.inference_canvas.configure(yscrollcommand=self.inference_vscroll.set)
        self.inference_vscroll.pack(side="right", fill="y")
        self.inference_canvas.pack(side="left", expand=True, fill="both")

        # Catch-all DnD registration: when the user drops onto the scrollable
        # canvas (which sits between the row widgets and the toplevel window),
        # tkinterdnd2 reports the drop here instead of on the inner widgets.
        # We forward it to ``_inference_on_drop(None, data)`` which figures out
        # the target impact via the pointer location.
        if self._dnd_available():
            # Register catch-all DnD on the scrollable canvas, the inner
            # frame, and the toplevel root window. Drops sometimes land on
            # the canvas window item or even the bare toplevel (especially
            # over padding/empty areas), and without a toplevel-level
            # handler the <<Drop>> event is silently dropped by Tk.
            targets = [self.inference_canvas, self.inference_inner,
                       self.inference_tab, self.root]
            for w_ in targets:
                try:
                    w_.drop_target_register("DND_Files")  # type: ignore[attr-defined]
                    w_.dnd_bind("<<Drop>>",  # type: ignore[attr-defined]
                                lambda e: self._inference_on_drop(None, e.data))
                except Exception:
                    pass

        info = ttk.Label(
            self.inference_inner,
            text=("Initial Biomass (ton) per Functional Group, used exclusively by inference.py "
                  "when biomass is initially spawned spatially. No random sampling is performed."),
            wraplength=700, justify="left",
        )
        info.pack(padx=10, pady=(10, 5), anchor="w")

        self.inference_list_frame = ttk.LabelFrame(self.inference_inner, text="Initial Biomass per FG")
        self.inference_list_frame.pack(fill="x", padx=10, pady=5)

        # Per-FG StringVars indexed by group_id
        self.inference_vars = {}

        # --- Impact maps section ---
        impact_info = ttk.Label(
            self.inference_inner,
            text=("Impact maps used by inference.py. For each unmuted impact you can "
                  "supply an .npz file containing a single 2-D float array (the key "
                  "name does not matter). Drop the file onto any zone (requires the "
                  "'tkinterdnd2' package) or click to browse. "
                  "Missing or muted maps are treated as an all-zero field at inference time. "
                  "Biomass and energy maps are still randomly spawned from the configured "
                  "initial biomass values."),
            wraplength=700, justify="left",
        )
        impact_info.pack(padx=10, pady=(10, 5), anchor="w")

        self.inference_impact_frame = ttk.LabelFrame(
            self.inference_inner, text="Impact Maps (.npz) per Impact Variable")
        self.inference_impact_frame.pack(fill="x", padx=10, pady=5)

        # Per-impact GUI state: impact_id -> dict(path_var, status_var, thumb_label, drop_zone, ...)
        self.inference_impact_widgets = {}
        # Keep PhotoImage refs alive (Tk garbage-collects otherwise).
        self._inference_thumb_refs = {}

        ttk.Button(self.inference_inner, text="Apply Inference Settings",
                   command=self.apply_inference_changes).pack(pady=10)

        self.refresh_inference_tab()

    def refresh_inference_tab(self):
        """Rebuild the per-FG input list to mirror the current project FGs."""
        if not hasattr(self, "inference_list_frame"):
            return
        for w in self.inference_list_frame.winfo_children():
            w.destroy()
        self.inference_vars = {}

        # Live validator: non-negative integer only (or empty during editing).
        def _is_nonneg_int(s):
            return s == "" or s.isdigit()
        vcmd = (self.inference_list_frame.register(_is_nonneg_int), "%P")

        entries = []
        for cat in ("decision_makers", "non_decision_makers"):
            for fg in self.project_data.get(cat, []) or []:
                entries.append((cat, fg))
        if not entries:
            ttk.Label(self.inference_list_frame,
                      text="(No FGs in project — add some in 'Project & FGs'.)").grid(
                row=0, column=0, padx=10, pady=10, sticky="w")
            return

        ttk.Label(self.inference_list_frame, text="Functional Group",
                  font=("TkDefaultFont", 9, "bold")).grid(row=0, column=0, sticky="w", padx=5, pady=4)
        ib_hdr = ttk.Label(self.inference_list_frame, text="Initial Biomass (ton)",
                           font=("TkDefaultFont", 9, "bold"))
        ib_hdr.grid(row=0, column=1, sticky="w", padx=5, pady=4)
        attach_help(ib_hdr, "inference_initial_biomass")

        # Sort alphabetically by display name within each category, DMs first.
        def _sort_key(item):
            cat, fg = item
            return (0 if cat == "decision_makers" else 1,
                    self.fg_display(fg['group_id']).lower())
        entries.sort(key=_sort_key)

        for i, (cat, fg) in enumerate(entries, start=1):
            gid = fg['group_id']
            muted = self._is_fg_muted(fg)
            lbl_text = self.fg_display(gid, include_sv=True)
            if muted:
                lbl_text += "  (muted)"
            lbl = tk.Label(self.inference_list_frame, text=lbl_text)
            if muted:
                lbl.configure(foreground=self.MUTED_FG_COLOR)
            lbl.grid(row=i, column=0, sticky="w", padx=5, pady=2)
            var = tk.StringVar()
            cur = fg.get("inference_initial_biomass")
            if cur is not None and cur != "":
                try:
                    var.set(str(int(round(float(cur)))))
                except (TypeError, ValueError):
                    var.set("")
            ent = ttk.Entry(self.inference_list_frame, textvariable=var, width=14,
                            validate="key", validatecommand=vcmd)
            ent.grid(row=i, column=1, sticky="w", padx=5, pady=2)
            attach_help(ent, "inference_initial_biomass")
            if muted:
                ent.configure(state="disabled")
            self.inference_vars[gid] = var

        # Rebuild the impact-map zones as well.
        self._refresh_inference_impact_maps()

    # ------------------------------------------------------------------
    # Inference impact maps (.npz loading + thumbnail preview)
    # ------------------------------------------------------------------
    def _dnd_available(self):
        """Return True if the Tk root supports tkinterdnd2 drop targets."""
        if getattr(self, "_dnd_available_cached", None) is not None:
            return self._dnd_available_cached
        ok = False
        try:
            import tkinterdnd2  # noqa: F401
            # ``drop_target_register`` is only injected onto widgets when the
            # root window was created via ``TkinterDnD.Tk()``.
            ok = hasattr(self.root, "TkdndVersion") or hasattr(
                tk.Frame(self.root), "drop_target_register")
        except Exception:
            ok = False
        self._dnd_available_cached = bool(ok)
        return self._dnd_available_cached

    def _baseline_map_status(self, entry):
        """One-line status of an impact's baseline map for the editor."""
        stored = (entry or {}).get('baseline_map')
        if not stored:
            return ("Drop .npz here or click to browse" if self._dnd_available()
                    else "Click to browse (.npz)")
        path = self._resolve_inference_map_path(stored)
        if not os.path.isfile(path):
            return f"{stored} (file not found: no baseline)"
        arr = self._peek_impact_npz((entry or {}).get('impact_id', ''), path)
        if arr is None:
            return f"{os.path.basename(path)} (unreadable: no baseline)"
        status = (f"{os.path.basename(path)}\nshape={arr.shape[0]}×{arr.shape[1]}  "
                  f"min={float(arr.min()):g}  max={float(arr.max()):g}")
        return status + self.MUTED_MAP_NOTE if entry.get('baseline_map_muted') else status

    def _sync_baseline_mute_widget(self, entry):
        """The Mute box of the baseline map: its state, usable only on a map
        of an impact that is not muted itself."""
        entry = entry or {}
        self.impact_baseline_mute_var.set(bool(entry.get('baseline_map_muted')))
        usable = bool(entry.get('baseline_map')) and not entry.get('muted')
        try:
            self.impact_baseline_mute_cb.configure(state="normal" if usable else "disabled")
        except tk.TclError:
            pass

    def _impact_toggle_baseline_mute(self):
        """Mute or unmute the selected impact's baseline map; the path stays."""
        entry = self._selected_impact_entry()
        if entry is None or entry.get('muted') or not entry.get('baseline_map'):
            self._sync_baseline_mute_widget(entry)
            return
        if self.impact_baseline_mute_var.get():
            entry['baseline_map_muted'] = True
        else:
            entry.pop('baseline_map_muted', None)
        self._mark_dirty()
        self._update_baseline_map_view(entry)
        self._sync_impact_spawn_visibility()
        self._refresh_impact_list_keep_selection()

    def _update_baseline_map_view(self, entry):
        """Status text and thumbnail of the selected impact's baseline map."""
        self.impact_baseline_status_var.set(self._baseline_map_status(entry))
        self._sync_baseline_mute_widget(entry)
        arr = None
        stored = (entry or {}).get('baseline_map')
        if stored:
            arr = self._peek_impact_npz(entry.get('impact_id', ''),
                                        self._resolve_inference_map_path(stored))
        photo = self._thumbnail_photo(arr) if arr is not None else None
        try:
            if photo is None:
                self.impact_baseline_thumb.configure(image='', width=8, height=4)
            else:
                self.impact_baseline_thumb.configure(image=photo, width=photo.width(),
                                                     height=photo.height())
        except tk.TclError:
            pass
        self._baseline_thumb_ref = photo  # prevent GC

    @staticmethod
    def _peek_impact_npz(impact_id, path):
        """The .npz's map without dialogs (None if unreadable), for display."""
        import numpy as _np
        try:
            with _np.load(path, allow_pickle=False) as data:
                if impact_id in data.files and data[impact_id].ndim == 2:
                    return _np.asarray(data[impact_id], dtype='float32')
                for k in data.files:
                    if data[k].ndim == 2:
                        return _np.asarray(data[k], dtype='float32')
        except Exception:
            return None
        return None

    def _impact_browse_baseline_map(self):
        """Pick the selected impact's baseline map (section 161).

        Today's field, e.g. fishing effort per cell: every training world
        gets it, and it is not read by inference - add the same file under
        the Inference tab for that.
        """
        entry = self._selected_impact_entry()
        if entry is None or entry.get('muted'):
            return
        path = filedialog.askopenfilename(
            title=f"Select baseline .npz for '{entry.get('impact_id', '')}'",
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")],
        )
        if path:
            self._impact_set_baseline_map(path)

    def _impact_on_drop_baseline(self, data):
        """tkinterdnd2 drop on the baseline zone: the first dropped file."""
        paths = self._parse_dnd_paths(data)
        if paths:
            self._impact_set_baseline_map(paths[0])

    def _impact_set_baseline_map(self, path):
        entry = self._selected_impact_entry()
        if entry is None or entry.get('muted'):
            return
        if self._read_impact_npz(entry.get('impact_id', ''), path) is None:
            return
        entry['baseline_map'] = self._format_inference_map_path(path)
        entry.pop('baseline_map_muted', None)  # a new file is meant to be used
        self._mark_dirty()
        self._update_baseline_map_view(entry)
        self._sync_impact_spawn_visibility()
        self._refresh_impact_list_keep_selection()

    def _impact_clear_baseline_map(self):
        entry = self._selected_impact_entry()
        if entry is None or entry.get('muted') or 'baseline_map' not in entry:
            return
        entry.pop('baseline_map', None)
        entry.pop('baseline_map_muted', None)
        self._mark_dirty()
        self._update_baseline_map_view(entry)
        self._sync_impact_spawn_visibility()
        self._refresh_impact_list_keep_selection()

    # ------------------------------------------------------------------
    # Depth map (simulation_settings.depth_map, section 207)
    # ------------------------------------------------------------------
    def _stored_depth_map(self):
        sim = (getattr(self, "project_data", None) or {}).get("simulation_settings")
        stored = sim.get("depth_map") if isinstance(sim, dict) else None
        return stored if isinstance(stored, str) and stored else None

    def _depth_map_array(self, path=None):
        """The depth map as stored in the file (m), or None if unreadable."""
        if path is None:
            stored = self._stored_depth_map()
            if stored is None:
                return None
            path = self._resolve_inference_map_path(stored)
        import numpy as np
        arr = self._peek_impact_npz("depth", path)
        if arr is None or not np.all(np.isfinite(arr)) or (arr < 0).any():
            return None
        return arr

    def _depth_map_status(self):
        """One-line status of the project's depth map for the header."""
        stored = self._stored_depth_map()
        if stored is None:
            return ("Drop .npz here or click to browse" if self._dnd_available()
                    else "Click to browse (.npz)")
        path = self._resolve_inference_map_path(stored)
        if not os.path.isfile(path):
            return f"{stored} (file not found: loading will fail)"
        arr = self._depth_map_array(path)
        if arr is None:
            return f"{os.path.basename(path)} (unreadable: loading will fail)"
        text = (f"{os.path.basename(path)}\nshape={arr.shape[0]}×{arr.shape[1]}  "
                f"{float(arr.min()):.0f}-{float(arr.max()):.0f} m  "
                f"mean {float(arr.mean()):.0f}")
        rw, rh = self._get_reference_grid()
        if (arr.shape[0], arr.shape[1]) != (rh, rw):
            text += f"\n(resampled to the {rw}×{rh} grid)"
        return text

    def _update_depth_map_view(self):
        """Status text and thumbnail of the project's depth map."""
        if not hasattr(self, "depth_map_status_var"):
            return
        self.depth_map_status_var.set(self._depth_map_status())
        arr = self._depth_map_array()
        photo = self._thumbnail_photo(arr) if arr is not None else None
        try:
            if photo is None:
                self.depth_map_thumb.configure(image='', width=8, height=4)
            else:
                self.depth_map_thumb.configure(image=photo, width=photo.width(),
                                               height=photo.height())
        except tk.TclError:
            pass
        self._depth_thumb_ref = photo  # prevent GC
        self._refresh_capacity_preview()
        # The 'depth' ref and the Equilibrium preview read the map.
        for store in (getattr(self, "spawn_vars", None),
                      getattr(self, "ndm_spawn_vars", None)):
            if store and store.get("preview_canvas") is not None:
                self._schedule_spawn_preview(store)

    def _browse_depth_map(self):
        path = filedialog.askopenfilename(
            title="Select the depth map (.npz, metres per cell)",
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")],
        )
        if path:
            self._set_depth_map(path)

    def _on_drop_depth_map(self, data):
        """tkinterdnd2 drop on the depth zone: the first dropped file."""
        paths = self._parse_dnd_paths(data)
        if paths:
            self._set_depth_map(paths[0])

    def _set_depth_map(self, path):
        """Store ``path`` as the project's depth map; False if unreadable."""
        if self._depth_map_array(path) is None:
            messagebox.showerror(
                "Invalid depth map",
                f"{path}\n\nneeds a 2-D array (key 'depth') of finite depths "
                "in metres >= 0.")
            return False
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict):
            sim = {}
            self.project_data["simulation_settings"] = sim
        sim["depth_map"] = self._format_inference_map_path(path)
        self._mark_dirty()
        self._update_depth_map_view()
        return True

    def _clear_depth_map(self):
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict) or "depth_map" not in sim:
            return
        sim.pop("depth_map", None)
        self._mark_dirty()
        self._update_depth_map_view()

    # ------------------------------------------------------------------
    # Capacity by depth (capacity_depth_table, section 207)
    # ------------------------------------------------------------------
    def _add_capacity_row(self, depth="", capacity=""):
        """Append a depth -> K row to the table editor."""
        frame = getattr(self, "capacity_rows_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        r = len(self.capacity_rows) + 1          # row 0 is the header
        dvar, kvar = tk.StringVar(value=str(depth)), tk.StringVar(value=str(capacity))
        dent = ttk.Entry(frame, textvariable=dvar, width=9)
        kent = ttk.Entry(frame, textvariable=kvar, width=9)
        dent.grid(row=r, column=0, sticky="w", padx=(0, 4), pady=1)
        kent.grid(row=r, column=1, sticky="w", padx=(0, 4), pady=1)
        attach_help([dent, kent], "capacity_depth_table")
        row = {"depth": dvar, "capacity": kvar}

        def _remove(rd=row):
            for w in rd["widgets"]:
                try:
                    w.destroy()
                except tk.TclError:
                    pass
            self.capacity_rows.remove(rd)
            self._mark_dirty()
            self._refresh_capacity_preview()

        rm = ttk.Button(frame, text="X", width=2, command=_remove)
        rm.grid(row=r, column=2, sticky="w", pady=1)
        row["widgets"] = [dent, kent, rm]
        for var in (dvar, kvar):
            var.trace_add("write", lambda *_a: self._refresh_capacity_preview())
        self.capacity_rows.append(row)
        self._refresh_capacity_preview()

    def _set_capacity_rows(self, table):
        """Replace the editor's rows with ``table`` (list of {depth_m, capacity})."""
        for row in list(getattr(self, "capacity_rows", [])):
            for w in row["widgets"]:
                try:
                    w.destroy()
                except tk.TclError:
                    pass
        self.capacity_rows = []
        for entry in table or []:
            if isinstance(entry, dict):
                self._add_capacity_row(f"{float(entry.get('depth_m', 0.0)):g}",
                                       f"{float(entry.get('capacity', 0.0)):g}")
        self._refresh_capacity_preview()

    def _collect_capacity_table(self):
        """(table or None, error or None) from the editor rows.

        Fully empty rows are skipped; no rows left = no table (the scalar
        Max Carrying Capacity applies). Validated with the runtime's
        parser (lib/world/habitat.parse_capacity_table)."""
        from lib.world import habitat
        rows = []
        for row in getattr(self, "capacity_rows", []):
            d, k = row["depth"].get().strip(), row["capacity"].get().strip()
            if not d and not k:
                continue
            try:
                rows.append({"depth_m": float(d), "capacity": float(k)})
            except ValueError:
                return None, f"row '{d}' / '{k}': depth and K must be numbers"
        if not rows:
            return None, None
        rows.sort(key=lambda r: r["depth_m"])
        try:
            habitat.parse_capacity_table({habitat.CAPACITY_TABLE_KEY: rows})
        except ValueError as exc:
            return None, str(exc)
        return rows, None

    # ------------------------------------------------------------------
    # Outside density by depth (outside_depth_table, section 245)
    # ------------------------------------------------------------------
    def _add_outside_row(self, depth="", weight=""):
        """Append a depth -> weight row to the open pool's depth shape."""
        frame = getattr(self, "outside_rows_frame", None)
        if frame is None or not frame.winfo_exists():
            return
        r = len(self.outside_rows) + 1          # row 0 is the header
        dvar, wvar = tk.StringVar(value=str(depth)), tk.StringVar(value=str(weight))
        dent = ttk.Entry(frame, textvariable=dvar, width=9)
        went = ttk.Entry(frame, textvariable=wvar, width=9)
        dent.grid(row=r, column=0, sticky="w", padx=(0, 4), pady=1)
        went.grid(row=r, column=1, sticky="w", padx=(0, 4), pady=1)
        attach_help([dent, went], "outside_depth_table")
        row = {"depth": dvar, "weight": wvar}

        def _remove(rd=row):
            for w in rd["widgets"]:
                try:
                    w.destroy()
                except tk.TclError:
                    pass
            self.outside_rows.remove(rd)
            self._mark_dirty()
            self._refresh_outside_preview()

        rm = ttk.Button(frame, text="X", width=2, command=_remove)
        rm.grid(row=r, column=2, sticky="w", pady=1)
        row["widgets"] = [dent, went, rm]
        for var in (dvar, wvar):
            var.trace_add("write", lambda *_a: self._refresh_outside_preview())
        self.outside_rows.append(row)
        self._refresh_outside_preview()

    def _set_outside_rows(self, table):
        """Replace the rows with ``table`` (list of {depth_m, weight})."""
        for row in list(getattr(self, "outside_rows", [])):
            for w in row["widgets"]:
                try:
                    w.destroy()
                except tk.TclError:
                    pass
        self.outside_rows = []
        for entry in table or []:
            if isinstance(entry, dict):
                self._add_outside_row(f"{float(entry.get('depth_m', 0.0)):g}",
                                      f"{float(entry.get('weight', 0.0)):g}")
        self._refresh_outside_preview()

    def _collect_outside_table(self):
        """(table or None, error or None) from the rows, validated with the
        runtime's parser (ecosystem_env/open_pool.parse_depth_table)."""
        from lib.environments.ecosystem_env import open_pool
        rows = []
        for row in getattr(self, "outside_rows", []):
            d, w = row["depth"].get().strip(), row["weight"].get().strip()
            if not d and not w:
                continue
            try:
                rows.append({"depth_m": float(d), "weight": float(w)})
            except ValueError:
                return None, f"row '{d}' / '{w}': depth and weight must be numbers"
        if not rows:
            return None, None
        rows.sort(key=lambda r: r["depth_m"])
        try:
            open_pool.parse_depth_table({open_pool.DEPTH_KEY: rows})
        except ValueError as exc:
            return None, str(exc)
        return rows, None

    def _refresh_outside_preview(self):
        """The shape on the project's depth map for the rows as typed."""
        if not hasattr(self, "outside_preview_var"):
            return
        from lib.environments.ecosystem_env import open_pool
        table, error = self._collect_outside_table()
        if error:
            text = error
        elif table is None:
            text = "No table: the outside density is flat over the cells."
        else:
            depth = self._depth_map_array()
            if depth is None:
                text = "No depth map in the project: the shape is flat until one is set."
            else:
                w = open_pool.depth_weight_map(
                    open_pool.parse_depth_table({open_pool.DEPTH_KEY: table}),
                    depth, depth.shape)
                text = (f"On the depth map (mean 1): weight {w.min():.2f} - "
                        f"{w.max():.2f} x the Outside Density.")
        self.outside_preview_var.set(text)

    def _refresh_capacity_preview(self):
        """K on the project's depth map for the rows as typed."""
        if not hasattr(self, "capacity_preview_var"):
            return
        from lib.world import habitat
        table, error = self._collect_capacity_table()
        photo = None
        if error:
            text = error
        elif table is None:
            text = "No table: Max Carrying Capacity applies everywhere."
        else:
            depth = self._depth_map_array()
            if depth is None:
                text = ("No depth map in the project: the scalar Max Carrying "
                        "Capacity applies until one is set.")
            else:
                K = habitat.capacity_map(
                    habitat.parse_capacity_table({habitat.CAPACITY_TABLE_KEY: table}), depth)
                text = (f"K on the depth map: mean {float(K.mean()):.1f}, "
                        f"{float(K.min()):.1f}-{float(K.max()):.1f} ton/cell")
                photo = self._thumbnail_photo(K)
        self.capacity_preview_var.set(text)
        try:
            if photo is None:
                self.capacity_preview_thumb.configure(image='', width=8, height=4)
            else:
                self.capacity_preview_thumb.configure(image=photo, width=photo.width(),
                                                      height=photo.height())
        except tk.TclError:
            pass
        self._capacity_thumb_ref = photo  # prevent GC
        # The Equilibrium spawn preview reads the rows as typed.
        store = getattr(self, "ndm_spawn_vars", None)
        if store and store.get("preview_canvas") is not None:
            self._schedule_spawn_preview(store)

    def _refresh_impact_list_keep_selection(self):
        try:
            sel = self.impact_listbox.curselection()
            self.update_impact_list()
            if sel:
                self.impact_listbox.selection_clear(0, "end")
                self.impact_listbox.selection_set(sel[0])
                self.on_impact_select()
        except tk.TclError:
            pass

    def _read_impact_npz(self, impact_id, path):
        """Validate an impact .npz and return its 2-D float32 array, or
        None after telling the user what is wrong. Shared by the Inference
        tab and the Impact Editor's baseline map."""
        import numpy as _np
        if not path or not os.path.isfile(path):
            messagebox.showwarning(
                "File not found",
                f"Could not open file:\n{path}")
            return None
        if not path.lower().endswith('.npz'):
            messagebox.showwarning(
                "Wrong file type",
                f"Only .npz files are accepted (got: {os.path.basename(path)}).")
            return None
        try:
            with _np.load(path, allow_pickle=False) as data:
                keys = list(data.files)
                arr = None
                # Priority 1: exact impact_id match.
                if impact_id in keys:
                    arr = data[impact_id]
                else:
                    # Priority 2: any 2-D array in the archive. Prefer the
                    # first one; ignore non-2D arrays (e.g. metadata vectors).
                    for k in keys:
                        cand = data[k]
                        if hasattr(cand, 'ndim') and cand.ndim == 2:
                            arr = cand
                            break
                if arr is None:
                    messagebox.showwarning(
                        "No 2-D array in .npz",
                        f"{os.path.basename(path)} does not contain any 2-D array "
                        f"that can be used as an impact map.\nKeys present: {keys}")
                    return None
                arr = _np.asarray(arr)
        except Exception as e:
            messagebox.showwarning("Invalid .npz",
                                   f"Could not read '{impact_id}' from {os.path.basename(path)}:\n{e}")
            return None
        if arr.ndim != 2:
            messagebox.showwarning(
                "Wrong shape",
                f"Array '{impact_id}' must be 2-D (got shape {arr.shape}).")
            return None
        try:
            arr_f = arr.astype('float32', copy=False)
        except Exception as e:
            messagebox.showwarning("Invalid dtype",
                                   f"Could not convert array to float32: {e}")
            return None
        if not _np.isfinite(arr_f).all():
            messagebox.showwarning(
                "Non-finite values",
                f"Array '{impact_id}' contains NaN or inf values; please clean before use.")
            return None
        return arr_f

    def _refresh_inference_impact_maps(self):
        """Rebuild the per-impact .npz drop-zone rows under the Inference tab."""
        if not hasattr(self, "inference_impact_frame"):
            return
        for w in self.inference_impact_frame.winfo_children():
            w.destroy()
        self.inference_impact_widgets = {}

        ivs = [iv for iv in self.project_data.get('impact_variables', []) or []
               if isinstance(iv, dict) and not iv.get('muted')]
        if not ivs:
            ttk.Label(self.inference_impact_frame,
                      text="(No unmuted impact variables — add some in 'Project & FGs'.)").grid(
                row=0, column=0, padx=10, pady=10, sticky="w")
            return

        # Sort alphabetically by display name.
        def _disp(iv):
            iid = iv.get('impact_id', '')
            return self.global_library.get("impact_definitions", {}).get(
                iid, {}).get("display_name", iid)
        ivs.sort(key=lambda iv: _disp(iv).lower())

        stored = (self.project_data.get('inference', {}) or {}).get('impact_maps', {}) or {}

        # Configure consistent column widths so each row's name / zone /
        # thumbnail / buttons line up vertically across all impacts.
        self.inference_impact_frame.columnconfigure(0, minsize=160)
        self.inference_impact_frame.columnconfigure(1, minsize=330)
        self.inference_impact_frame.columnconfigure(2, minsize=90)
        self.inference_impact_frame.columnconfigure(3, minsize=80)

        for i, iv in enumerate(ivs):
            iid = iv['impact_id']
            disp = _disp(iv)

            # A transparent ``row_frame`` is kept only as a logical handle for
            # DnD registration (covers the whole row's area). The actual
            # visible widgets are gridded directly into
            # ``inference_impact_frame`` so their columns align across rows.
            row_frame = self.inference_impact_frame

            ttk.Label(row_frame, text=disp,
                      font=("TkDefaultFont", 9, "bold")).grid(
                row=i, column=0, sticky="w", padx=(5, 8), pady=4)

            # Drop / browse zone — a sunken frame with status text.
            zone = tk.Frame(row_frame, relief="groove", borderwidth=2,
                            width=320, height=70, bg="#f4f4f4")
            zone.grid(row=i, column=1, sticky="w", padx=(0, 10), pady=4)
            zone.grid_propagate(False)
            dnd_active = self._dnd_available()
            default_msg = ("Drop .npz here or click to browse"
                           if dnd_active else "Click to browse (.npz)")
            status_var = tk.StringVar(value=default_msg)
            status_lbl = tk.Label(zone, textvariable=status_var, bg="#f4f4f4",
                                  wraplength=300, justify="center")
            status_lbl.place(relx=0.5, rely=0.5, anchor="center")
            attach_help([zone, status_lbl], "inference_impact_map")

            # Bind click on the zone itself for browsing.
            def _browse(_e=None, k=iid):
                self._inference_browse_map(k)
            zone.bind("<Button-1>", _browse)
            status_lbl.bind("<Button-1>", _browse)

            # Register the zone as a DnD drop target if the root is a
            # TkinterDnD-enabled window. Without that the <<Drop>> event
            # will never fire, so we silently skip registration and the
            # user can still click to browse.
            # Defer DnD registration until after thumb_lbl/btns exist so we can
            # register the whole row — see below.
            dnd_widgets_to_register = [zone, status_lbl]

            # Thumbnail preview (PhotoImage installed on demand).
            thumb_lbl = tk.Label(row_frame, bg="#ffffff", width=8, height=4,
                                 relief="solid", borderwidth=1)
            thumb_lbl.grid(row=i, column=2, sticky="w", padx=(0, 10), pady=4)

            btns = ttk.Frame(row_frame)
            btns.grid(row=i, column=3, sticky="w", pady=4)
            ttk.Button(btns, text="Clear",
                       command=lambda k=iid: self._inference_clear_map(k)).pack(side="left")
            mute_var = tk.BooleanVar(value=False)
            mute_cb = ttk.Checkbutton(btns, text="Mute", variable=mute_var,
                                      command=lambda k=iid: self._inference_toggle_map_mute(k))
            mute_cb.pack(side="left", padx=(6, 0))
            attach_help([mute_cb], "inference_impact_map_mute")

            self.inference_impact_widgets[iid] = {
                'status_var': status_var,
                'thumb_lbl': thumb_lbl,
                'zone': zone,
                'path': None,
                'mute_var': mute_var,
                'mute_cb': mute_cb,
            }

            # Register DnD on every widget in the row so the <<Drop>> event
            # fires no matter where on the row the user releases the file.
            # This is necessary because the row lives inside a scrollable
            # Canvas, where DnD events on inner widgets can otherwise be
            # swallowed by the canvas window item.
            if dnd_active:
                for w_ in dnd_widgets_to_register + [thumb_lbl, row_frame, btns]:
                    try:
                        w_.drop_target_register("DND_Files")  # type: ignore[attr-defined]
                        w_.dnd_bind("<<Drop>>",  # type: ignore[attr-defined]
                                    lambda e, k=iid: self._inference_on_drop(k, e.data))
                    except Exception:
                        pass

            # Load any previously stored path.
            stored_path = stored.get(iid)
            if stored_path:
                resolved = self._resolve_inference_map_path(stored_path)
                self._inference_set_map(iid, resolved, persist=False, store_path=stored_path)
            self._inference_sync_mute_view(iid)

    def _inference_muted_maps(self):
        """Impact ids whose inference map is muted (the path stays stored)."""
        section = (self.project_data.get('inference') or {}).get('impact_maps_muted')
        return list(section) if isinstance(section, (list, tuple)) else []

    def _inference_set_map_muted(self, impact_id, muted):
        kept = [iid for iid in self._inference_muted_maps() if iid != impact_id]
        if muted:
            kept.append(impact_id)
        if kept:
            self.project_data.setdefault('inference', {})['impact_maps_muted'] = sorted(kept)
            return
        infer = self.project_data.get('inference')
        if isinstance(infer, dict):
            infer.pop('impact_maps_muted', None)
            if not infer:
                self.project_data.pop('inference', None)

    def _inference_sync_mute_view(self, impact_id):
        """The row's Mute box and status note; the box needs a stored map."""
        w = self.inference_impact_widgets.get(impact_id)
        if w is None:
            return
        muted = impact_id in self._inference_muted_maps()
        stored = (self.project_data.get('inference') or {}).get('impact_maps') or {}
        w['mute_var'].set(muted)
        w['mute_cb'].configure(state="normal" if stored.get(impact_id) else "disabled")
        text = w['status_var'].get().replace(self.MUTED_MAP_NOTE, "")
        w['status_var'].set(text + self.MUTED_MAP_NOTE if muted else text)

    def _inference_toggle_map_mute(self, impact_id):
        w = self.inference_impact_widgets.get(impact_id)
        if w is None:
            return
        stored = (self.project_data.get('inference') or {}).get('impact_maps') or {}
        if stored.get(impact_id):
            self._inference_set_map_muted(impact_id, bool(w['mute_var'].get()))
            self._mark_dirty()
        self._inference_sync_mute_view(impact_id)

    def _inference_browse_map(self, impact_id):
        path = filedialog.askopenfilename(
            title=f"Select .npz file for '{impact_id}'",
            filetypes=[("NumPy archive", "*.npz"), ("All files", "*.*")],
        )
        if path:
            self._inference_set_map(impact_id, path, persist=True)

    def _inference_clear_map(self, impact_id):
        w = self.inference_impact_widgets.get(impact_id)
        if w is None:
            return
        w['path'] = None
        w['status_var'].set("Drop .npz here or click 'Browse…'")
        w['thumb_lbl'].configure(image='', text='')
        self._inference_thumb_refs.pop(impact_id, None)
        # Remove from project_data
        infer = self.project_data.setdefault('inference', {})
        maps = infer.setdefault('impact_maps', {})
        maps.pop(impact_id, None)
        if not maps:
            infer.pop('impact_maps', None)
        if not infer:
            self.project_data.pop('inference', None)
        self._inference_set_map_muted(impact_id, False)
        self._inference_sync_mute_view(impact_id)

    def _inference_impact_under_pointer(self):
        """Return the impact_id whose row currently contains the mouse pointer.

        Used as a fallback when DnD is registered on a shared parent widget
        (canvas/root) rather than on each row. Walks up the widget hierarchy
        from the widget under the pointer until it finds one of the per-row
        zones registered in ``inference_impact_widgets``.
        """
        try:
            x = self.root.winfo_pointerx()
            y = self.root.winfo_pointery()
            w = self.root.winfo_containing(x, y)
        except Exception:
            return None
        # Build reverse lookup: widget -> impact_id.
        zone_to_iid = {}
        for iid, info in self.inference_impact_widgets.items():
            zone = info.get('zone')
            if zone is not None:
                zone_to_iid[str(zone)] = iid
                # Also map all descendants of the zone's parent row_frame.
                parent = zone.master
                if parent is not None:
                    zone_to_iid[str(parent)] = iid
                    for child in parent.winfo_children():
                        zone_to_iid[str(child)] = iid
        cur = w
        while cur is not None:
            key = str(cur)
            if key in zone_to_iid:
                return zone_to_iid[key]
            try:
                cur = cur.master
            except Exception:
                break
        return None

    def _inference_on_drop(self, impact_id, data):
        """Handle tkinterdnd2 drop event (best-effort).

        ``impact_id`` may be ``None`` when the drop was registered on a shared
        widget (canvas/root); in that case we locate the row under the pointer.
        """
        if not data:
            return
        if impact_id is None:
            impact_id = self._inference_impact_under_pointer()
            if impact_id is None:
                return
        paths = self._parse_dnd_paths(data)
        if paths:
            self._inference_set_map(impact_id, paths[0], persist=True)

    @staticmethod
    def _parse_dnd_paths(data):
        """tkinterdnd2 passes a brace-quoted, space-separated list of paths."""
        paths = []
        cur, in_brace = [], False
        for ch in data or "":
            if ch == '{':
                in_brace = True
                continue
            if ch == '}':
                in_brace = False
                paths.append(''.join(cur))
                cur = []
                continue
            if ch == ' ' and not in_brace:
                if cur:
                    paths.append(''.join(cur))
                    cur = []
                continue
            cur.append(ch)
        if cur:
            paths.append(''.join(cur))
        return paths

    def _resolve_inference_map_path(self, stored):
        """Resolve a stored (possibly relative) path against the project file dir."""
        if os.path.isabs(stored):
            return stored
        base = os.path.dirname(self.project_path) if self.project_path else os.getcwd()
        return os.path.normpath(os.path.join(base, stored))

    def _format_inference_map_path(self, abs_path):
        """Return path stored in YAML: relative to project dir if inside, else absolute."""
        if not self.project_path:
            return abs_path
        proj_dir = os.path.dirname(os.path.abspath(self.project_path))
        ap = os.path.abspath(abs_path)
        try:
            common = os.path.commonpath([proj_dir, ap])
        except ValueError:
            return ap
        if common == proj_dir:
            return os.path.relpath(ap, proj_dir)
        return ap

    def _inference_set_map(self, impact_id, path, persist=True, store_path=None):
        """Validate the .npz, update GUI (status + thumbnail), and (optionally) persist."""
        w = self.inference_impact_widgets.get(impact_id)
        if w is None:
            return
        arr_f = self._read_impact_npz(impact_id, path)
        if arr_f is None:
            if not path or not os.path.isfile(path):
                w['status_var'].set("Drop .npz here or click 'Browse…'")
            return
        # Optional sanity-check against the per-impact [value_min, value_max].
        ie = self._find_impact_entry(impact_id) or {}
        vmin = ie.get('value_min')
        vmax = ie.get('value_max')
        try:
            vmin_f = float(vmin) if vmin is not None and vmin != "" else None
            vmax_f = float(vmax) if vmax is not None and vmax != "" else None
        except (TypeError, ValueError):
            vmin_f = vmax_f = None
        amin, amax = float(arr_f.min()), float(arr_f.max())
        warn_range = ""
        if vmin_f is not None and amin < vmin_f - 1e-9:
            warn_range = f"  ⚠ min={amin:g} below value_min={vmin_f:g}"
        if vmax_f is not None and amax > vmax_f + 1e-9:
            warn_range = (warn_range or "") + f"  ⚠ max={amax:g} above value_max={vmax_f:g}"

        # Update GUI
        w['path'] = os.path.abspath(path)
        H, W_ = arr_f.shape
        w['status_var'].set(
            f"{os.path.basename(path)}\nshape={H}×{W_}  "
            f"min={amin:g}  max={amax:g}{warn_range}")
        self._render_inference_thumbnail(impact_id, arr_f)

        # Persist into project_data (relative path if inside the project dir).
        if persist:
            stored = self._format_inference_map_path(w['path'])
            infer = self.project_data.setdefault('inference', {})
            maps = infer.setdefault('impact_maps', {})
            maps[impact_id] = stored
            self._inference_set_map_muted(impact_id, False)  # a new file is meant to be used
            self._inference_sync_mute_view(impact_id)
        elif store_path is not None:
            # Keep whatever path was loaded from disk (no rewrite).
            pass

    def _render_inference_thumbnail(self, impact_id, arr):
        """Render a small grayscale thumbnail of ``arr`` (min/max normalised for display only)."""
        photo = self._thumbnail_photo(arr)
        if photo is None:
            return
        w = self.inference_impact_widgets.get(impact_id)
        if w is None:
            return
        w['thumb_lbl'].configure(image=photo, text='', width=photo.width(), height=photo.height())
        self._inference_thumb_refs[impact_id] = photo  # prevent GC

    @staticmethod
    def _thumbnail_photo(arr):
        """~80x64 grayscale PhotoImage of ``arr`` (min/max normalised), or
        None without PIL."""
        try:
            from PIL import Image, ImageTk
        except Exception:
            return None
        a = arr.astype('float32', copy=False)
        amin = float(a.min())
        amax = float(a.max())
        if amax > amin:
            disp = (a - amin) / (amax - amin)
        else:
            disp = a * 0.0
        disp = (disp * 255.0).clip(0, 255).astype('uint8')
        img = Image.fromarray(disp, mode='L')
        # Fit into ~80×64 pixels (preserve aspect).
        img.thumbnail((80, 64))
        return ImageTk.PhotoImage(img)

    def apply_inference_changes(self):
        """Persist the inference-tab values onto the project FG entries."""
        # Build a lookup from group_id to its entry across both categories.
        for cat in ("decision_makers", "non_decision_makers"):
            for fg in self.project_data.get(cat, []) or []:
                gid = fg.get('group_id')
                if gid is None or gid not in self.inference_vars:
                    continue
                if self._is_fg_muted(fg):
                    # Skip muted FGs entirely — their stored value is preserved.
                    continue
                raw = self.inference_vars[gid].get()
                if raw == "":
                    fg.pop("inference_initial_biomass", None)
                    continue
                try:
                    v = int(raw)
                    if v < 0:
                        v = 0
                except ValueError:
                    fg.pop("inference_initial_biomass", None)
                    continue
                fg["inference_initial_biomass"] = v
        self._mark_dirty()
        messagebox.showinfo(
            "Success",
            "Inference initial biomass updated on project entries. Remember to Save Project."
        )

    def refresh_matrix(self):
        for widget in self.matrix_container.winfo_children():
            widget.destroy()
        for widget in self.impact_container.winfo_children():
            widget.destroy()

        fgs = sorted(self._all_fg_ids(), key=lambda fg_id: self.fg_display(fg_id).lower())
        # Row IDs are restricted to decision-making FGs: non-decision-makers
        # have no policy/interaction choices to configure, so they only ever
        # appear as columns (potential prey / observable / impact targets).
        dm_ids = {fg['group_id']
                  for fg in (self.project_data.get('decision_makers', []) or [])}
        dm_fgs = [fid for fid in fgs if fid in dm_ids]
        if not fgs:
            ttk.Label(self.matrix_container, text="Add FGs to the project to see interaction matrices.").pack(padx=10, pady=10)
            ttk.Label(self.impact_container, text="Add FGs to the project to see impact interactions.").pack(padx=10, pady=10)
            return

        self.matrix_entries = {}
        self.matrix_widgets = {}
        self.matrix_tables = {}
        self.matrix_col_headers = {}
        self.matrix_row_headers = {}
        
        # Section 177: non decision makers that graze (microzooplankton) are
        # rows of the matrices their grazing reads - Predation, M2, handling
        # time, attack rate, mixed-layer depth and the grazer-only keys.
        grazer_fgs = self._grazer_ids(fgs, dm_ids)
        pred_fgs = sorted(dm_fgs + grazer_fgs, key=lambda f: self.fg_display(f).lower())

        # FG Interactions tab. The predator's own ``max_intake_rate`` (FG
        # Editor, "Project & FGs" tab) is the default attack rate; the
        # "Attack Rate a" matrix below overrides it per pair (section 134).
        self.create_matrix_section("Predation (row eats column)", "preys_on", pred_fgs, fgs, cell_type="bool",
                                   parent=self.matrix_container)

        # Literature predation mortality M2 (1/yr) of the column FG caused
        # by the row FG. While the pair is checked it is added to the
        # column FG's derived growth_rate (lib/world/growth_budget.py), so
        # checking / unchecking a predator raises / lowers the prey's
        # growth at once; a column with somatic_production (Gross
        # production) pays that instead (sections 250, 306): it ignores M2.
        # Cell active only if preys_on=True.
        self.create_matrix_section(
            "Predation Mortality M2 (1/yr; row's predation on column, added to column's growth unless it has Gross production)",
            "predation_mortality", pred_fgs, fgs, cell_type="nonneg_float",
            parent=self.matrix_container)
        self._build_derived_growth_panel(fgs)

        # Observability matrix: definierar vilka FGs varje FG kan observera i
        # sitt input space. Muteade rader/kolumner gråmarkeras och
        # deaktiveras precis som i predationsmatrisen. Om en observerad FG
        # är muteed matas 0 in i policynätverket vid träning/inferens.
        # Placerad direkt under predationsmatrisen eftersom de är tätt
        # kopplade (preys_on => observes forceras True).
        self.create_matrix_section(
            "Observability (row observes column)", "observes",
            dm_fgs, fgs, cell_type="bool", parent=self.matrix_container)

        # Section 275: the encounter components of each observation pair
        # (what the row MET of the column in the tick, own cell and the four
        # neighbours). Stored on the ``_observes_`` pair; active only while
        # Observability is checked (the diagonal always).
        own_frame = self.create_matrix_section(
            "Encounter, own cell (row meets column: share:kappa, ...; shares sum to 1)",
            "encounter_own", dm_fgs, fgs,
            cell_type="encounter_list", parent=self.matrix_container)
        self._add_matrix_note(
            own_frame,
            "Components 'share:kappa' separated by commas, e.g. 0.5:1.12, "
            "0.5:56000: kappa = encounters per 6 h tick per t/km2 of the "
            "column's visible density (the editor stores the library's 6 h "
            "value; the loader rescales it to --tick-length), inf = a diffuse "
            "target met wherever present. Each tick the row sees the density "
            "with P = sum share (1 - exp(-kappa n)), else 0. Own-cell shares "
            "sum to 1. Derived from detection radii, swim paths and target "
            "units by research_notes/Observabilitetsparen/scripts/"
            "encounter_components.py (write with apply_encounter.py). Once "
            "one pair carries the rule every observed pair must, the "
            "diagonal included; Apply refuses otherwise, as the loader does.")
        nbr_frame = self.create_matrix_section(
            "Encounter, neighbours (share:kappa, ...; shares sum to P(enter))",
            "encounter_neighbour", dm_fgs, fgs,
            cell_type="encounter_list", parent=self.matrix_container)
        self._add_matrix_note(
            nbr_frame,
            "As the own cell, per neighbour: the shares sum to the share of "
            "the row's tracks that enter it (P(enter), 0 for a row that does "
            "not move). A neighbour not entered shows the own cell's reading. "
            "Both matrices are given together or both left empty.")

        # Assimilation Factor matrix: fraktion av bytets energiinnehåll
        # som faktiskt tas upp vid predation. Värden i [0, 1], default 1.0.
        # Dynamiskt kopplad till predationsmatrisen: en cell är aktiv
        # endast om motsvarande preys_on=True.
        self.create_matrix_section(
            "Assimilation Factor (row eats column)", "assimilation_factor",
            dm_fgs, fgs, cell_type="unit_slider", parent=self.matrix_container)

        # Handling time matrix (Holling Type II 'h'). Non-negativ float,
        # default 0.0 (= pure Type I). Cell aktiv endast om preys_on=True.
        self.create_matrix_section(
            "Handling time (row eats column)", "handling_time",
            pred_fgs, fgs, cell_type="nonneg_float", parent=self.matrix_container)

        # Pair attack rate a (section 134; per-pair values from encounter
        # theory since section 220). Empty = the row's own Max Intake Rate.
        attack_frame = self.create_matrix_section(
            self._format_tick_label(
                "Attack Rate a (row's max_intake_rate on column, per {tick})"),
            "max_intake_rate", pred_fgs, fgs,
            cell_type="number_optional", parent=self.matrix_container)
        self._add_matrix_note(
            attack_frame,
            "Empty cell = the row's own Max Intake Rate (FG Editor). Type II: "
            "per tonne of prey per cell, half-saturation 1/(a h). Type III: "
            "per (t/cell)^2, half-saturation 1/sqrt(a h). The library is "
            "calibrated at a 6 h tick; other tick lengths rescale a at load. "
            "A grazing non decision maker (section 177) grazes only on pairs "
            "with an a here (Holling II per tonne of grazer).")

        # Holling type per pair (section 141).
        response_frame = self.create_matrix_section(
            "Functional Response (Holling type of the pair: 2 or 3)",
            "functional_response", dm_fgs, fgs,
            cell_type="response_optional", parent=self.matrix_container)
        self._add_matrix_note(
            response_frame,
            "Empty = by diet breadth: a specialist gets Type III, a "
            "generalist Type II.")

        # Visibility floor matrix: minsta synliga fraktion av kolumn-FG:n
        # för rad-FG:n även när kolumnen gömmer sig (pi_rest -> 1).
        # Detektion är en egenskap hos PARET, inte hos bytet: tumlare
        # använder biosonar och påverkas inte av den visuella krypsis som
        # skyddar sill från sjöfågel (Section 71.12 i mareld_resume.txt).
        # Tom cell = ärv kolumn-FG:ns eget ``visibility_floor`` från
        # FG-editorn. Cell aktiv endast om preys_on=True.
        floor_frame = self.create_matrix_section(
            "Visibility Floor (min visible fraction of column to row)",
            "visibility_floor", dm_fgs, fgs,
            cell_type="unit_optional", parent=self.matrix_container)
        self._add_matrix_note(
            floor_frame,
            "Empty cell = inherit the prey FG's own Visibility Floor "
            "(FG Editor). A value here overrides it for this "
            "predator-prey pair only.")

        # Daylight calendar (section 137 in mareld_resume.txt): light-
        # dependent attack rate for visual predators. Only active when
        # the project enables simulation_settings.daylight.
        self.create_matrix_section(
            "Dark Ratio (row's attack rate in darkness / in daylight)",
            "dark_ratio", dm_fgs, fgs,
            cell_type="unit_optional", parent=self.matrix_container)
        threshold_frame = self.create_matrix_section(
            "Light Threshold (sun elevation in degrees at half detection)",
            "light_threshold_deg", dm_fgs, fgs,
            cell_type="signed_optional", parent=self.matrix_container)
        self._add_matrix_note(
            threshold_frame,
            "Used only when the project's Daylight calendar is on. "
            "Empty Dark Ratio (or 1) = the pair does not depend on "
            "light. The library attack rate stays the annual mean; "
            f"empty threshold = {DAYLIGHT_DEFAULT_THRESHOLD_DEG:g} deg "
            "(end of civil twilight).")

        # Grazers feed on concentration (section 177): a(t) = a M_ref/M(t).
        mixed_frame = self.create_matrix_section(
            "Mixed-Layer Reference Depth (m; grazer pairs)",
            "mixed_layer_reference_m", pred_fgs, fgs,
            cell_type="number_optional", parent=self.matrix_container)
        self._add_matrix_note(
            mixed_frame,
            "Empty = a constant. A depth M_ref makes the pair's attack rate "
            "a M_ref / M(t), M(t) the month's mixed-layer depth (a prey in "
            "the subsurface layer: M_ref / H(t), H the layer thickness), so "
            "a grazer feeds on concentration. Needs the Daylight calendar's "
            "light climate.")

        if grazer_fgs:
            # Section 177: ERSEM's food-perception threshold of a grazing
            # non decision maker's pair.
            food_frame = self.create_matrix_section(
                "Food Threshold (grazer pairs: F0, t/km2 at the reference depth)",
                "food_threshold", grazer_fgs, fgs,
                cell_type="number_optional", parent=self.matrix_container)
            self._add_matrix_note(
                food_frame,
                "Empty = none. The grazer perceives F F / (F + F0) of the prey "
                "F, a sigmoid response at low prey that leaves it a refuge; "
                "scaled with the mixed layer like the half-saturation.")
            # Section 182: the edible share of a producer with a nutrient pool.
            pool_cols = [fid for fid in fgs if (self.global_library.get(
                "species_definitions", {}).get(fid) or {}).get(
                    "nutrient_half_saturation") not in (None, "", 0, 0.0)]
            if pool_cols:
                edible_frame = self.create_matrix_section(
                    "Edibility Floor (grazer pairs: edible share e0 at an empty pool, [0, 1])",
                    "edibility_floor", grazer_fgs, pool_cols,
                    cell_type="number_optional", parent=self.matrix_container)
                self.create_matrix_section(
                    "Edibility Half-Saturation (grazer pairs: K, umol N/l)",
                    "edibility_half_saturation_umol_l", grazer_fgs, pool_cols,
                    cell_type="number_optional", parent=self.matrix_container)
                self._add_matrix_note(
                    edible_frame,
                    "Both or neither. The grazer sees e = e0 + (1 - e0) N/(N + K) "
                    "of the producer, N its nutrient pool: as the pool runs dry the "
                    "community shifts to cells the grazer cannot take. Columns: "
                    "producers with a Nutrient Half-Saturation.")

        # Share of the prey within the predator's reach (section 208).
        access_frame = self.create_matrix_section(
            "Accessible Fraction (share of column within row's reach, (0, 1])",
            "accessible_fraction", dm_fgs, fgs,
            cell_type="number_optional", parent=self.matrix_container)
        self._add_matrix_note(
            access_frame,
            "Empty = 1. Scales the prey biomass in the pair's functional "
            "response and harvest cap; observations are untouched. A pair "
            "on a group with a Juvenile Stage takes either this or a Stage "
            "Access, not both.")

        # Juvenile compartments (stages.py): per-pair stage access on the
        # groups with a juvenile_stage, "f_J, f_A"; empty = the pair's
        # accessible_fraction (1 by default) on both parts.
        species_defs = self.global_library.get("species_definitions", {}) or {}
        staged = [fid for fid in fgs
                  if isinstance(species_defs.get(fid), dict)
                  and species_defs[fid].get("juvenile_stage")]
        # Section 244.9: a prey without a compartment is a column too when
        # a pair already carries a stage_access on it (one share, f_J = f_A).
        inter_defs = self.global_library.get("interaction_definitions", {}) or {}
        staged += [fid for fid in fgs if fid not in staged and any(
            isinstance(d, dict) and d.get("stage_access") not in (None, "", [])
            and k.endswith("_preys_on_" + fid) for k, d in inter_defs.items())]
        if staged:
            stage_frame = self.create_matrix_section(
                "Stage Access (row's share of column's juveniles, adults: f_J, f_A)",
                "stage_access", dm_fgs, staged,
                cell_type="pair_optional", parent=self.matrix_container)
            self._add_matrix_note(
                stage_frame,
                "Only groups with a Juvenile Stage (FG Editor) are columns. "
                "Two values in [0, 1], e.g. 0.43, 0.027: the share of the "
                "juvenile and of the adult tonnes the row can reach (its "
                "prey-size window). Empty = both parts at the pair's "
                "accessible_fraction (1 unless set in the library). A "
                "column without a Juvenile Stage is one pool: give f_J = "
                "f_A (section 244.9).")

        # Section 245: a pair's attack rate by the cell's bed depth
        # (depth_access_table). Columns: the open pools and any prey a pair
        # already carries a table on.
        merged_defs = self._merged_species_defs()
        depth_cols = [fid for fid in fgs
                      if isinstance(merged_defs.get(fid), dict)
                      and merged_defs[fid].get("outside_density") not in (None, "")]
        depth_cols += [fid for fid in fgs if fid not in depth_cols and any(
            isinstance(d, dict) and d.get("depth_access_table") not in (None, "", [])
            and k.endswith("_preys_on_" + fid) for k, d in inter_defs.items())]
        if depth_cols:
            depth_frame = self.create_matrix_section(
                "Depth Access (row's attack rate by bed depth: depth m:factor, ...)",
                "depth_access_table", dm_fgs, depth_cols,
                cell_type="depth_table", parent=self.matrix_container)
            self._add_matrix_note(
                depth_frame,
                "Rows 'depth:factor' separated by commas, e.g. 99.9:0.162, "
                "100:0.029, 149.9:0.029, 150:0: the pair's encounter per bed "
                "depth (linear between rows, held outside). Renormalised to a "
                "mean of 1 over the depth map's cells, so the attack rate "
                "stays the grid mean; it multiplies a only. Empty = a "
                "constant attack rate.")

        # Impact Interactions tab: Impact Affects (boolean) and Impact Tables (table editor per cell)
        impacts = [iv['impact_id'] for iv in self.project_data.get('impact_variables', [])]
        impacts.sort(key=lambda imp: self.global_library.get("impact_definitions", {}).get(imp, {}).get("display_name", imp).lower())
        if impacts:
            # Every group, non decision makers included: bottom trawling
            # kills benthos too (section 161). Only the biomass factor acts
            # on a non decision maker; it has no action costs to scale.
            self.create_matrix_section("Impact Affects (row impacted by column)", "impact_affects", fgs, impacts,
                                       cell_type="bool", parent=self.impact_container)
            tables_frame = self.create_matrix_section(
                "Impact Tables (value, biomass factor, energy factor)", "impact_table", fgs, impacts,
                cell_type="table", parent=self.impact_container)
            self._add_matrix_note(
                tables_frame,
                "Non decision makers (benthos, phytoplankton) use only the "
                "biomass factor: they take no actions, so the energy "
                "factor has no cost to scale.")
        else:
            ttk.Label(self.impact_container, text="Add impact variables to the project to see impact interactions.").pack(padx=10, pady=10)


        # Link predation checkboxes to assimilation_factor entry+slider enable-state.
        # x preys on y = false => motsvarande fg-par i assimilationsmatrisen deaktiveras.
        for key, data in self.matrix_entries.items():
            preys_var = data.get("preys_on")
            if preys_var is None:
                continue
            for dep_key in ("assimilation_factor", "handling_time",
                            "visibility_floor", "predation_mortality",
                            "dark_ratio", "light_threshold_deg",
                            "stage_access", "depth_access_table") + PAIR_OPTIONAL_KEYS:
                dep_widget = self.matrix_widgets.get(key, {}).get(dep_key)
                if dep_widget is None:
                    continue
                def make_updater(var=preys_var, cell=dep_widget):
                    def update(*_):
                        enabled = bool(var.get())
                        target = "normal" if enabled else "disabled"
                        try:
                            cell.configure(state=target)
                        except tk.TclError:
                            pass
                        self._set_widget_tree_state(cell, enabled)
                    return update
                updater = make_updater()
                preys_var.trace_add("write", updater)
                updater()

        # Link predation checkboxes to observability matrix:
        # x preys on y  ==>  x observes y is forced True and the
        # observability checkbox is disabled (the user cannot uncheck
        # observability of a prey). When predation is cleared the
        # observability cell becomes editable again (its previous value
        # is preserved unless it was forced on by this link — in which
        # case it stays True so the user can manually clear it if
        # desired). Self-references and muted-row/col cases are handled
        # by their own disable-paths (later in this method) and are
        # still respected: they may add more disabled-state on top but
        # cannot override the True+disabled set here.
        for key, data in self.matrix_entries.items():
            preys_var = data.get("preys_on")
            if preys_var is None:
                continue
            if "_preys_on_" not in key:
                continue
            row_id, col_id = key.split("_preys_on_", 1)
            obs_key = f"{row_id}_observes_{col_id}"
            obs_entry = self.matrix_entries.get(obs_key, {})
            obs_var = obs_entry.get("observes")
            obs_widget = self.matrix_widgets.get(obs_key, {}).get("observes")
            if obs_var is None or obs_widget is None:
                continue
            def make_obs_updater(pvar=preys_var, ovar=obs_var, owid=obs_widget,
                                 r=row_id, c=col_id):
                def update(*_):
                    if bool(pvar.get()):
                        ovar.set(True)
                        try:
                            owid.configure(state="disabled")
                        except tk.TclError:
                            pass
                    else:
                        # Re-enable only if not a self-reference (which
                        # is permanently disabled by create_matrix_section).
                        if r != c:
                            try:
                                owid.configure(state="normal")
                            except tk.TclError:
                                pass
                return update
            obs_updater = make_obs_updater()
            preys_var.trace_add("write", obs_updater)
            obs_updater()

        # Section 275: an encounter cell is active only while its pair is
        # observed (the diagonal is always observed).
        for key, data in self.matrix_entries.items():
            obs_var = data.get("observes")
            if obs_var is None:
                continue
            for enc_key in ENCOUNTER_KEYS:
                enc_widget = self.matrix_widgets.get(key, {}).get(enc_key)
                if enc_widget is None:
                    continue
                def make_enc_updater(var=obs_var, cell=enc_widget):
                    def update(*_):
                        try:
                            cell.configure(state="normal" if var.get() else "disabled")
                        except tk.TclError:
                            pass
                    return update
                enc_updater = make_enc_updater()
                obs_var.trace_add("write", enc_updater)
                enc_updater()

        # Link impact_affects checkboxes to impact_table button enable-state
        for key, data in self.matrix_entries.items():
            affects_var = data.get("impact_affects")
            if affects_var is None:
                continue
            table_widget = self.matrix_widgets.get(key, {}).get("impact_table")
            if table_widget is None:
                continue
            def make_impact_updater(var=affects_var, widget=table_widget):
                def update(*_):
                    widget.configure(state="normal" if var.get() else "disabled")
                return update
            updater = make_impact_updater()
            affects_var.trace_add("write", updater)
            updater()

        # Disable widgets belonging to muted FGs (rows and columns) or muted
        # impact variables (columns). Values stay visible but cannot be edited.
        muted_fgs = {fid for fid in self._all_fg_ids() if self._is_fg_id_muted(fid)}
        muted_impacts = {iv['impact_id'] for iv in self.project_data.get('impact_variables', []) or []
                         if self._is_impact_muted(iv)}
        for key, widgets in self.matrix_widgets.items():
            # Parse row/col from the key.
            if "_observes_" in key:
                row_id, col_id = key.split("_observes_", 1)
                disable = row_id in muted_fgs or col_id in muted_fgs
            elif "_preys_on_" in key:
                row_id, col_id = key.split("_preys_on_", 1)
                disable = row_id in muted_fgs or col_id in muted_fgs
            elif "_impacted_by_" in key:
                row_id, col_id = key.split("_impacted_by_", 1)
                disable = row_id in muted_fgs or col_id in muted_impacts
            else:
                disable = False
            if not disable:
                continue
            for w in widgets.values():
                try:
                    w.configure(state="disabled")
                except tk.TclError:
                    # Container widgets (ttk.Frame) don't support 'state';
                    # disable all leaf children recursively instead.
                    self._set_widget_tree_state(w, False)

        # Lighter header text for muted FGs/impacts (rows and columns).
        for row_id, labels in self.matrix_row_headers.items():
            color = self.MUTED_FG_COLOR if row_id in muted_fgs else "black"
            for lbl in labels:
                try:
                    lbl.configure(foreground=color)
                except tk.TclError:
                    pass
        for (kind, col_id), labels in self.matrix_col_headers.items():
            if kind == "impact":
                muted = col_id in muted_impacts
            else:
                muted = col_id in muted_fgs
            color = self.MUTED_FG_COLOR if muted else "black"
            for lbl in labels:
                try:
                    lbl.configure(foreground=color)
                except tk.TclError:
                    pass

        # Live re-derivation of every growth_rate on check/uncheck, on
        # edits of the M2 matrix and, through the predator's ideal
        # reserve s* (section 160), of assimilation and handling time.
        for key, data in self.matrix_entries.items():
            if PREYS_ON not in key:
                continue
            for dk in ("preys_on", "predation_mortality",
                       "assimilation_factor", "handling_time"):
                v = data.get(dk)
                if v is not None:
                    v.trace_add("write",
                                lambda *_a: self._on_predation_matrix_changed())
        self._on_predation_matrix_changed()

        ttk.Button(self.matrix_container, text="Apply All Matrix Changes", command=self.apply_matrix_changes).pack(pady=10)
        if impacts:
            ttk.Button(self.impact_container, text="Apply All Matrix Changes", command=self.apply_matrix_changes).pack(pady=10)

    # ------------------------------------------------------------------
    # Derived growth rate (lib/world/growth_budget.py)
    # ------------------------------------------------------------------
    def _active_project_fg_ids(self):
        """Project FGs that exist for the simulation (muted = absent)."""
        return [fid for fid in self._all_fg_ids()
                if not self._is_fg_id_muted(fid)]

    # Section 375: the site values (outside exchange, recruit import,
    # spawning in the box, ...) live on the project's group entry, the
    # biology in the library (lib/config/site_parameters.py). The panels,
    # the checks and the growth budgets read the two laid together, as the
    # loader does; Apply writes each half back to its own file.
    def _project_fg_entry(self, fg_id):
        """The project manifest's entry of ``fg_id`` (muted too), or None."""
        return site_parameters.project_entries(
            getattr(self, "project_data", None) or {}).get(fg_id)

    def _merged_spec(self, fg_id):
        """``fg_id``'s library spec with the project's site values over it."""
        spec = self.current_fg_configs.get(fg_id)
        if not isinstance(spec, dict):
            spec = (self.global_library.get("species_definitions", {}) or {}).get(fg_id)
        entry = self._project_fg_entry(fg_id)
        if not isinstance(spec, dict) and not site_parameters.site_values(entry):
            return spec
        try:
            return site_parameters.merge_species(spec or {}, entry, fg_id)
        except ValueError:
            return spec

    def _merged_species_defs(self):
        """Every library spec with the project's site values over it."""
        library = {"species_definitions":
                   self.global_library.get("species_definitions", {}) or {}}
        try:
            merged = site_parameters.merge_library(
                library, getattr(self, "project_data", None) or {})
        except ValueError:
            merged = library
        return merged["species_definitions"]

    def _live_interactions(self):
        """Library interactions overlaid with the matrix's current state.

        The matrix is only written to the library on "Apply All Matrix
        Changes"; the derived growth rates shown in the GUI must follow
        the checkboxes immediately, so they read the widgets.
        """
        lib = self.global_library.get("interaction_definitions", {}) or {}
        out = {k: dict(v) for k, v in lib.items() if isinstance(v, dict)}
        for key, data in (getattr(self, "matrix_entries", {}) or {}).items():
            if PREYS_ON not in key:
                continue
            entry = out.setdefault(key, {})
            pv = data.get("preys_on")
            if pv is not None:
                entry["preys_on"] = bool(pv.get())
            mv = data.get("predation_mortality")
            if mv is not None:
                try:
                    entry["predation_mortality"] = float(mv.get() or 0.0)
                except (TypeError, ValueError, tk.TclError):
                    entry["predation_mortality"] = 0.0
            # The predator's ideal reserve s* (section 160) reads the
            # pair's assimilation and handling time; an empty or invalid
            # cell keeps the library value.
            for dk in ("assimilation_factor", "handling_time"):
                var = data.get(dk)
                if var is None:
                    continue
                try:
                    raw = var.get()
                    if raw not in ("", None):
                        entry[dk] = float(raw)
                except (TypeError, ValueError, tk.TclError):
                    pass
        return out

    def _budget_for(self, fg_id, interactions=None, species=None):
        species_defs = self._merged_species_defs()
        if interactions is None:
            interactions = self._live_interactions()
        if species is None:
            species = self._merged_spec(fg_id) or species_defs.get(fg_id)
        return growth_budget(fg_id, species_defs, interactions,
                             active_predators=self._active_project_fg_ids(),
                             species=species, latitude_deg=self._site_latitude())

    def _build_derived_growth_panel(self, fg_ids):
        """Read-only table of every derived growth_rate, live."""
        title = ttk.Label(
            self.matrix_container,
            text="Derived growth_rate per {tick} (live; r_max + M1 + checked M2)".replace(
                "{tick}", tick_label(self.get_tick_hours())))
        attach_help(title, "growth:panel")
        frame = ttk.LabelFrame(self.matrix_container, labelwidget=title)
        frame.pack(fill="x", padx=10, pady=(0, 10))
        dm_ids = {fg.get("group_id")
                  for fg in (self.project_data.get("decision_makers", []) or [])}
        # One frame per FG; _on_predation_matrix_changed fills it with
        # one label per budget term so each term has its own hover help.
        self.derived_growth_rows = {}
        row = 0
        for fid in fg_ids:
            name = ttk.Label(frame, text=self.fg_display(fid))
            name.grid(row=row, column=0, sticky="w", padx=5, pady=1)
            attach_help(name, "growth:dm_formula" if fid in dm_ids
                        else "growth:ndm_formula")
            terms = ttk.Frame(frame)
            terms.grid(row=row, column=1, sticky="w", padx=5, pady=1)
            self.derived_growth_rows[fid] = terms
            row += 1
        ttk.Label(
            frame, foreground=self.MUTED_FG_COLOR,
            text=("A prey's growth_rate is derived when its r_max > 0 "
                  "(FG Editor). Checking a predator adds its M2 to the prey's "
                  "budget, unchecking removes it; muted FGs count as absent. "
                  "Applied to the library with 'Apply All Matrix Changes'."),
            wraplength=700, justify="left").grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=(4, 2))

    def _on_predation_matrix_changed(self):
        interactions = self._live_interactions()
        for fid, terms in (getattr(self, "derived_growth_rows", {}) or {}).items():
            budget = self._budget_for(fid, interactions)
            if budget is None:
                spec = self.current_fg_configs.get(fid) or {}
                pieces = [(f"{spec.get('growth_rate', '')}  (hand-set, no r_max)",
                           "hand_set")]
            elif budget.error:
                pieces = [(budget.error, "error")]
            else:
                pieces = budget.describe_terms()
                stored = (self.current_fg_configs.get(fid) or {}).get("growth_rate")
                try:
                    if stored is not None and abs(float(stored) - budget.growth_rate) > (
                            1e-5 * max(abs(budget.growth_rate), 1e-12)):
                        pieces.append((f"   [library: {float(stored):.6g} until applied]",
                                       "library_note"))
                except (TypeError, ValueError):
                    pass
            self._render_growth_terms(terms, fid, budget, pieces)
        self._update_editor_growth_display(interactions)

    def _render_growth_terms(self, frame, fg_id, budget, pieces,
                             foreground="#333333"):
        """Fill a derived-growth formula row, one label per term.

        Used by the Derived growth_rate panel (FG Interactions) and the
        breakdown line under the FG Editor.

        Each quantity of the budget gets the general help for its kind
        plus a first line with this FG's own numbers (value, and what
        the term adds to g per tick).
        """
        try:
            if not frame.winfo_exists():
                return
        except tk.TclError:
            return
        for child in frame.winfo_children():
            child.destroy()
        name = self.fg_display(fg_id)
        for text, term in pieces:
            lbl = ttk.Label(frame, text=text, foreground=foreground,
                            padding=0)
            lbl.pack(side="left", padx=0, pady=0)
            if term is None:
                continue
            kind, _, pred = term.partition(":")
            attach_help(lbl, f"growth:{kind}",
                        prefix=self._growth_term_caption(name, budget, kind, pred))

    @staticmethod
    def _growth_term_caption(name, budget, kind, pred):
        """First line of a derived-growth term's hover help."""
        if budget is None or budget.error:
            return name
        if kind == "growth_rate":
            return (f"{name}: g = {budget.growth_rate:.6g} per tick "
                    f"(gross {budget.gross_annual:.4g} per year)")
        if kind == "r_max":
            return (f"{name}: r_max = {budget.r_max:g} per year, adds "
                    f"{budget.per_tick(budget.r_max):.4g} per tick to g")
        if kind == "somatic":
            return (f"{name}: P = {budget.somatic:g} per year, the measured gross "
                    f"production g pays; M1 and the booked M2 stay out (sections 250, 306)")
        if kind == "m1":
            per_tick = -math.expm1(-budget.m1_annual / TICKS_PER_YEAR)
            return (f"{name}: M1 = {budget.m1_annual:.4g} per year "
                    f"(Natural Mortality {per_tick:.4g} per tick), adds "
                    f"{budget.per_tick(budget.m1_annual):.4g} per tick to g")
        if kind == "m2":
            m2 = budget.predation.get(pred, 0.0)
            return (f"{name}: M2 caused by {pred} = {m2:g} per year, adds "
                    f"{budget.per_tick(m2):.4g} per tick to g")
        if kind == "gate":
            u = budget.maintenance
            if budget.reference_fill is None:
                return (f"{name}: 1 - u = {budget.gate:g} "
                        f"(full reserve; Maintenance Level u = {u:g})")
            if getattr(budget, "field_fill", None) is not None:
                return (f"{name}: s* - u = {budget.gate:.4g} (s* = "
                        f"{budget.reference_fill:.4g} = Growth paid at fill, the field "
                        f"mean fill (section 340); u = {u:g})")
            return (f"{name}: s* - u = {budget.gate:.4g} (ideal reserve "
                    f"s* = {budget.reference_fill:.4g}, u = {u:g}; best prey "
                    f"{budget.best_prey} at the ceiling "
                    f"{budget.ideal_intake:.4g} MJ/t per tick, eat cost "
                    f"{budget.ideal_cost:.4g}; Pmax {budget.pmax_annual:.4g} "
                    f"per year)")
        if kind == "ticks_per_year":
            return f"{TICKS_PER_YEAR:g} ticks per year"
        if kind == "season":
            return (f"{name}: x {budget.season_factor:.4g} (budget paid over "
                    f"{12.0 / budget.season_factor:g} feeding months)")
        return name

    # FG Editor fields the derived growth_rate depends on (section 160:
    # the ideal reserve s* reads the energy ones).
    GROWTH_BUDGET_KEYS = ("r_max", "somatic_production", "natural_mortality", "maintenance_level",
                          "max_energy_reserve", "energy_content",
                          "resting_metabolism", "feeding_cost",
                          "max_intake_rate", "income_growth_kappa",
                          "material_growth_share",
                          "feeding_season_months", "appetite",
                          "sda_fraction", "growth_cost", "ashore_share",
                          "growth_reference_fill")

    def _update_editor_growth_display(self, interactions=None):
        """Show the derived growth_rate of the FG open in the editor."""
        category = getattr(self, "active_fg_category", None)
        if category is None:
            return
        is_dm = category == "decision_makers"
        prop_vars = self.prop_vars if is_dm else self.ndm_prop_vars
        info_frame = getattr(
            self, "growth_info_frame" if is_dm else "ndm_growth_info_frame", None)
        row = self._ranged_rows.get(("dm:" if is_dm else "ndm:") + "growth_rate")
        try:
            listbox = self._listbox_for(category)
            sel = listbox.curselection()
        except Exception:
            return
        fgs = self.project_data.get(category, []) or []
        if not sel or sel[0] >= len(fgs):
            return
        fg_entry = fgs[sel[0]]
        fg_id = fg_entry.get("group_id")
        spec = dict(self._merged_spec(fg_id) or {})
        spec["is_decision_maker"] = is_dm
        for k in self.GROWTH_BUDGET_KEYS:
            if k in prop_vars:
                raw = prop_vars[k].get()
                if k == "appetite":
                    # Section 240: a string field; empty = the gate.
                    form = str(raw or "").strip().lower()
                    spec[k] = form if form == "reserve_room" else "gate"
                    continue
                try:
                    spec[k] = float(raw) if raw not in ("", None) else 0.0
                except (TypeError, ValueError):
                    pass
        budget = self._budget_for(fg_id, interactions, species=spec)
        derived = budget is not None and not budget.error
        if derived:
            prop_vars["growth_rate"].set(f"{budget.growth_rate:.6g}")
        if info_frame is not None:
            if budget is None:
                pieces = [("growth_rate is hand-set (r_max = 0).", "hand_set")]
            else:
                pieces = budget.describe_terms()
            self._render_growth_terms(info_frame, fg_id, budget, pieces,
                                      foreground=self.MUTED_FG_COLOR)
        if row is not None and not self._is_fg_muted(fg_entry):
            state = "disabled" if derived else "normal"
            for w in (row.get("entry"), row.get("scale")):
                if w is None:
                    continue
                try:
                    w.configure(state=state)
                except tk.TclError:
                    pass

    def _sync_derived_growth_rates(self):
        """Write every derived growth_rate into the library (on apply)."""
        species_defs = self.global_library.get("species_definitions", {}) or {}
        merged_defs = self._merged_species_defs()
        interactions = self.global_library.get("interaction_definitions", {}) or {}
        changed = []
        for fid in self._all_fg_ids():
            spec = species_defs.get(fid)
            if not has_budget(merged_defs.get(fid)):    # an open pool's density is a site value
                continue
            budget = growth_budget(fid, merged_defs, interactions,
                                   active_predators=self._active_project_fg_ids(),
                                   latitude_deg=self._site_latitude())
            if budget is None or budget.error:
                continue
            new = float(f"{budget.growth_rate:.6g}")
            old = spec.get("growth_rate")
            if not self._same_derived(old, new):
                spec["growth_rate"] = new
                changed.append(f"{fid}: {old} -> {new:.6g}")
            if fid in self.current_fg_configs and self.current_fg_configs[fid] is not spec:
                self.current_fg_configs[fid]["growth_rate"] = new
        self._update_editor_growth_display()
        return changed

    def create_matrix_section(self, title, data_key, row_ids, col_ids, cell_type="entry", parent=None):
        if parent is None:
            parent = self.matrix_container
        frame = ttk.LabelFrame(parent, text=title)
        frame.pack(fill="x", padx=10, pady=10)

        impact_keys = ("impact_affects", "impact_table")
        # Track header labels so refresh_matrix can apply muted styling
        # (lighter foreground) to entire row/column header text.
        if not hasattr(self, "matrix_col_headers"):
            self.matrix_col_headers = {}
        if not hasattr(self, "matrix_row_headers"):
            self.matrix_row_headers = {}
        # Headers — use tk.Label so we can recolour per-label.
        corner = tk.Label(frame, text="Group \\ Var")
        corner.grid(row=0, column=0, padx=5, pady=5)
        attach_help(corner, f"matrix:{data_key}")
        for j, col_id in enumerate(col_ids):
            # Use display_name from impact_definitions if available
            if data_key in impact_keys:
                label_text = self.global_library.get("impact_definitions", {}).get(col_id, {}).get("display_name", col_id)
            else:
                label_text = self.fg_display(col_id)
            hdr = tk.Label(frame, text=label_text)
            hdr.grid(row=0, column=j+1, padx=5, pady=5)
            kind = "impact" if data_key in impact_keys else "fg"
            self.matrix_col_headers.setdefault((kind, col_id), []).append(hdr)

        for i, row_id in enumerate(row_ids):
            row_label = self.fg_display(row_id)
            rhdr = tk.Label(frame, text=row_label)
            rhdr.grid(row=i+1, column=0, padx=5, pady=5)
            self.matrix_row_headers.setdefault(row_id, []).append(rhdr)
            for j, col_id in enumerate(col_ids):
                # Unique key for storage
                if data_key in impact_keys:
                    key = f"{row_id}_impacted_by_{col_id}"
                elif data_key in ("observes",) + ENCOUNTER_KEYS:
                    key = f"{row_id}_observes_{col_id}"
                else:
                    key = f"{row_id}_preys_on_{col_id}"
                
                if key not in self.matrix_entries:
                    self.matrix_entries[key] = {}

                # Look for existing value in library
                existing = self.global_library.get("interaction_definitions", {}).get(key, {})
                if cell_type == "entry":
                    _default = ""
                elif cell_type == "unit_slider":
                    _default = 1.0
                elif cell_type == "nonneg_float":
                    _default = 0.0
                elif cell_type in ("unit_optional", "signed_optional", "pair_optional",
                                   "number_optional", "response_optional", "depth_table",
                                   "encounter_list"):
                    # Empty = inherit the column FG's own species-level
                    # value; do NOT materialise an explicit default here
                    # (that would silently override every prey default).
                    _default = ""
                else:
                    _default = False
                val = existing.get(data_key, _default)

                if cell_type == "bool":
                    # Self-reference in the Observability matrix: a DM
                    # always observes itself (B_own/E_own are part of the
                    # center observation by construction). Force the cell
                    # to True and disable it so the user cannot toggle it
                    # off. This is independent of mute state.
                    force_self_observe = (data_key == "observes" and row_id == col_id)
                    if force_self_observe:
                        val = True
                    var = tk.BooleanVar(value=bool(val))
                    # Use classic tk.Checkbutton (not ttk) because its
                    # indicator visibly dims when state="disabled", which
                    # makes muted rows/columns clearly inactive even when
                    # the box is checked. ttk.Checkbutton's indicator is
                    # theme-controlled and often looks identical when
                    # checked+disabled vs checked+normal.
                    widget = tk.Checkbutton(frame, variable=var,
                                            disabledforeground=self.MUTED_FG_COLOR)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                    if force_self_observe:
                        widget.configure(state="disabled")
                elif cell_type == "unit_slider":
                    # Enkelt entry-fält med värde i [0, 1]. Default = 1.0
                    # (full assimilation). Live-validering: bara värden i
                    # [0, 1] accepteras i entry-fältet. (Sliders borttagna
                    # på användarens begäran.)
                    cur_val = val
                    if cur_val == "" or cur_val is None:
                        cur_val = 1.0
                    try:
                        cur_f = float(cur_val)
                    except (TypeError, ValueError):
                        cur_f = 1.0
                    cur_f = max(0.0, min(1.0, cur_f))
                    var = tk.StringVar(value=f"{cur_f:g}")

                    def _validate_unit(proposed):
                        if proposed in ("", "."):
                            return True
                        try:
                            v = float(proposed)
                        except ValueError:
                            return False
                        return 0.0 <= v <= 1.0
                    vcmd = (frame.register(_validate_unit), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=6,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "unit_optional":
                    # Optional value in [0, 1] (t.ex. visibility_floor per
                    # predator-byte-par). Tom cell = ärv default från
                    # kolumn-FG:ns egen species-parameter (se
                    # förklaringstexten under matrisen i refresh_matrix).
                    cur_val = val
                    if cur_val is None:
                        cur_val = ""
                    if cur_val != "":
                        try:
                            cur_f = max(0.0, min(1.0, float(cur_val)))
                            cur_val = f"{cur_f:g}"
                        except (TypeError, ValueError):
                            cur_val = ""
                    var = tk.StringVar(value=str(cur_val))

                    def _validate_unit_opt(proposed):
                        if proposed in ("", "."):
                            return True
                        try:
                            v = float(proposed)
                        except ValueError:
                            return False
                        return 0.0 <= v <= 1.0
                    vcmd = (frame.register(_validate_unit_opt), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=6,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "signed_optional":
                    # Optional signed float (light_threshold_deg: sun
                    # elevation in degrees, may be negative). Empty =
                    # module default. Range [-18, 10]: below -18 deg the
                    # sky is fully dark, above 10 deg fully light.
                    cur_val = val
                    if cur_val is None:
                        cur_val = ""
                    if cur_val != "":
                        try:
                            cur_f = max(-18.0, min(10.0, float(cur_val)))
                            cur_val = f"{cur_f:g}"
                        except (TypeError, ValueError):
                            cur_val = ""
                    var = tk.StringVar(value=str(cur_val))

                    def _validate_signed_opt(proposed):
                        if proposed in ("", "-", ".", "-."):
                            return True
                        try:
                            v = float(proposed)
                        except ValueError:
                            return False
                        return -18.0 <= v <= 10.0
                    vcmd = (frame.register(_validate_signed_opt), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=6,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "depth_table":
                    # Section 245: rows "depth:factor, ..."; checked when
                    # the matrix is applied.
                    cur_val = ""
                    if isinstance(val, list):
                        cur_val = ", ".join(
                            f"{float(r.get('depth_m', 0.0)):g}:{float(r.get('factor', 0.0)):g}"
                            for r in val if isinstance(r, dict))
                    var = tk.StringVar(value=cur_val)

                    def _validate_depth(proposed):
                        return all(ch in "0123456789.,:e- " for ch in proposed)
                    vcmd = (frame.register(_validate_depth), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=30,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "encounter_list":
                    # Section 275: "share:kappa, ..." (kappa may be inf);
                    # checked when the matrix is applied.
                    var = tk.StringVar(value=self._encounter_text(val))

                    def _validate_encounter(proposed):
                        return all(ch in "0123456789.,:eE-+ inf" for ch in proposed)
                    vcmd = (frame.register(_validate_encounter), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=22,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "pair_optional":
                    # Two values in [0, 1] (stage_access: f_J, f_A); empty =
                    # no stage access. Keystrokes are free; the values are
                    # checked when the matrix is applied.
                    cur_val = ""
                    if isinstance(val, (list, tuple)) and len(val) == 2:
                        cur_val = ", ".join(f"{float(v):g}" for v in val)
                    var = tk.StringVar(value=cur_val)

                    def _validate_pair(proposed):
                        return all(ch in "0123456789., " for ch in proposed)
                    vcmd = (frame.register(_validate_pair), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=13,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "number_optional":
                    # Optional pair number (attack rate, accessible
                    # fraction, mixed-layer reference depth); empty = the
                    # key is absent. Keystrokes are free within the
                    # characters of a float (1e-05 included); the range is
                    # checked when the matrix is applied
                    # (_parse_pair_value).
                    cur_val = ""
                    if val not in ("", None):
                        try:
                            # Shortest round-trip text: re-applying an
                            # untouched cell must not round the value.
                            cur_val = repr(float(val))
                        except (TypeError, ValueError):
                            cur_val = str(val)
                    var = tk.StringVar(value=cur_val)

                    def _validate_number(proposed):
                        return all(ch in "0123456789.eE-+" for ch in proposed)
                    vcmd = (frame.register(_validate_number), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=8,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "response_optional":
                    # Holling type of the pair: "2", "3" or empty (the
                    # engine's default by diet breadth).
                    cur_val = ""
                    if val not in ("", None, 0, 0.0):
                        try:
                            cur_val = str(int(val))
                        except (TypeError, ValueError):
                            cur_val = str(val)
                    var = tk.StringVar(value=cur_val)

                    def _validate_response(proposed):
                        return proposed in ("", "2", "3")
                    vcmd = (frame.register(_validate_response), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=3,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "nonneg_float":
                    # Icke-negativt float-fält (t.ex. handling_time).
                    # Default = 0.0. Live-validering: bara >=0 accepteras.
                    cur_val = val
                    if cur_val == "" or cur_val is None:
                        cur_val = 0.0
                    try:
                        cur_f = float(cur_val)
                    except (TypeError, ValueError):
                        cur_f = 0.0
                    if cur_f < 0.0:
                        cur_f = 0.0
                    var = tk.StringVar(value=f"{cur_f:g}")

                    def _validate_nonneg(proposed):
                        if proposed in ("", "."):
                            return True
                        try:
                            v = float(proposed)
                        except ValueError:
                            return False
                        return v >= 0.0
                    vcmd = (frame.register(_validate_nonneg), "%P")

                    widget = ttk.Entry(frame, textvariable=var, width=6,
                                       validate="key", validatecommand=vcmd)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                elif cell_type == "table":
                    # Load existing table (list of dicts) from library, if any
                    existing_table = existing.get("impact_table")
                    if not isinstance(existing_table, list):
                        existing_table = []
                    if not hasattr(self, "matrix_tables"):
                        self.matrix_tables = {}
                    self.matrix_tables[key] = [dict(row) for row in existing_table]
                    var = None  # tables are not stored in a tk var
                    widget = ttk.Button(
                        frame, text="Edit Table…",
                        command=lambda k=key, r=row_id, c=col_id: self.open_impact_table_editor(k, r, c),
                    )
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                else:
                    var = tk.StringVar(value=str(val))
                    widget = ttk.Entry(frame, textvariable=var, width=10)
                    widget.grid(row=i+1, column=j+1, padx=2, pady=2)
                if var is not None:
                    self.matrix_entries[key][data_key] = var
                attach_help(widget, f"matrix:{data_key}",
                            prefix=self._matrix_cell_caption(
                                data_key, row_id, col_id))
                if not hasattr(self, "matrix_widgets"):
                    self.matrix_widgets = {}
                if key not in self.matrix_widgets:
                    self.matrix_widgets[key] = {}
                self.matrix_widgets[key][data_key] = widget
        return frame

    def _matrix_cell_caption(self, data_key, row_id, col_id):
        """First line of a matrix cell's hover help: which pair it is."""
        if data_key in ("impact_affects", "impact_table"):
            col = self.global_library.get("impact_definitions", {}).get(
                col_id, {}).get("display_name", col_id)
            return f"{self.fg_display(row_id)} x {col}"
        if data_key == "observes":
            return f"{self.fg_display(row_id)} observes {self.fg_display(col_id)}"
        return f"{self.fg_display(row_id)} eats {self.fg_display(col_id)}"

    def _add_matrix_note(self, frame, text):
        """Muted explanatory text under a matrix, wrapped to its width.

        The label follows the matrix box: its wraplength tracks the
        box's width, so the note never sets the width of the tab and
        always breaks at the box's right edge.
        """
        note = ttk.Label(self.matrix_container, foreground=self.MUTED_FG_COLOR,
                         text=text, justify="left", wraplength=400)
        note.pack(fill="x", padx=10, pady=(0, 10))

        def follow(event):
            width = max(100, event.width - 4)
            if note.cget("wraplength") != width:
                note.configure(wraplength=width)
        frame.bind("<Configure>", follow, add="+")
        return note

    # ------------------------------------------------------------------
    # Mute (soft-delete) helpers
    # ------------------------------------------------------------------
    # An FG or impact variable that is "muted" is semantically equivalent to
    # being removed from the project (it does not exist for train.py /
    # inference.py / config_loader), but its configuration is preserved so it
    # can be unmuted later without re-entering values. The muted flag lives on
    # the project FG/impact entry (per-project state), not in the library.

    MUTED_FG_COLOR = "gray60"
    # Last line of a muted map's status text (baseline and inference maps).
    MUTED_MAP_NOTE = "\nMuted: not used"

    # Display unit per impact_id (shown in parentheses after the impact's
    # display name in the project's Impact Variables list and after the
    # "Value" header in the impact-table editor under "Impact Interactions").
    IMPACT_UNITS = {
        # Fishing effort density per cell, EMODnet units (section 161).
        "bottom_trawling": "MW-h/km²/year",
        "pelagic_trawling": "MW-h/km²/year",
        "windfarm_noise": "dB",
        "rotor": "fraction/cell",
    }

    def _impact_unit(self, impact_id):
        return self.IMPACT_UNITS.get(impact_id, "undefined")

    def _grazer_ids(self, fgs, dm_ids):
        """Section 177: the non decision makers among ``fgs`` that graze -
        a checked ``<id>_preys_on_`` pair or a Growth Efficiency."""
        species = self.global_library.get("species_definitions", {}) or {}
        inter = self.global_library.get("interaction_definitions", {}) or {}
        out = []
        for fid in fgs:
            if fid in dm_ids:
                continue
            spec = species.get(fid) or {}
            if spec.get("growth_efficiency") not in (None, "", 0, 0.0) or any(
                    k.startswith(f"{fid}_preys_on_") and isinstance(d, dict)
                    and d.get("preys_on") for k, d in inter.items()):
                out.append(fid)
        return out

    def _missing_encounter_pairs(self):
        """Section 275: the observation pairs the loader would refuse for a
        missing encounter rule (config_loader.missing_encounter_pairs on the
        project's active groups)."""
        from lib.config.config_loader import missing_encounter_pairs
        active = [fg.get("group_id") for cat in ("decision_makers", "non_decision_makers")
                  for fg in self.project_data.get(cat, []) or []
                  if isinstance(fg, dict) and not self._is_fg_muted(fg)]
        dms = [fg.get("group_id") for fg in self.project_data.get("decision_makers", []) or []
               if isinstance(fg, dict) and not self._is_fg_muted(fg)]
        return missing_encounter_pairs(
            self.global_library.get("interaction_definitions") or {}, dms, active)

    def _is_fg_muted(self, fg_entry):
        return bool(isinstance(fg_entry, dict) and fg_entry.get("muted"))

    def _is_impact_muted(self, iv_entry):
        return bool(isinstance(iv_entry, dict) and iv_entry.get("muted"))

    def _find_fg_entry(self, fg_id):
        for cat in ("decision_makers", "non_decision_makers"):
            for fg in self.project_data.get(cat, []) or []:
                if fg.get('group_id') == fg_id:
                    return fg
        return None

    def _find_impact_entry(self, impact_id):
        for iv in self.project_data.get('impact_variables', []) or []:
            if iv.get('impact_id') == impact_id:
                return iv
        return None

    def _is_fg_id_muted(self, fg_id):
        e = self._find_fg_entry(fg_id)
        return self._is_fg_muted(e) if e else False

    def _apply_listbox_mute_styling(self):
        """Recolour listbox rows so muted entries appear in a lighter colour."""
        # DM list
        if hasattr(self, 'fg_listbox'):
            for i, fg in enumerate(self.project_data.get('decision_makers', []) or []):
                color = self.MUTED_FG_COLOR if self._is_fg_muted(fg) else ""
                try:
                    self.fg_listbox.itemconfig(i, foreground=color)
                except tk.TclError:
                    pass
        # NDM list
        if hasattr(self, 'ndm_listbox'):
            for i, fg in enumerate(self.project_data.get('non_decision_makers', []) or []):
                color = self.MUTED_FG_COLOR if self._is_fg_muted(fg) else ""
                try:
                    self.ndm_listbox.itemconfig(i, foreground=color)
                except tk.TclError:
                    pass
        # Impact list
        if hasattr(self, 'impact_listbox'):
            for i, iv in enumerate(self.project_data.get('impact_variables', []) or []):
                color = self.MUTED_FG_COLOR if self._is_impact_muted(iv) else ""
                try:
                    self.impact_listbox.itemconfig(i, foreground=color)
                except tk.TclError:
                    pass

    def _refresh_mute_button_labels(self):
        """Update Mute/Unmute button text to reflect current selection state."""
        def _label_for_fg(category, btn):
            if not hasattr(self, btn.__class__.__name__):
                pass
            listbox = self._listbox_for(category)
            sel = listbox.curselection()
            fgs = self.project_data.get(category, []) or []
            if not sel or sel[0] >= len(fgs):
                btn.configure(text="Mute", state="disabled")
                return
            muted = self._is_fg_muted(fgs[sel[0]])
            btn.configure(text="Unmute" if muted else "Mute", state="normal")

        if hasattr(self, 'dm_mute_btn'):
            _label_for_fg("decision_makers", self.dm_mute_btn)
        if hasattr(self, 'ndm_mute_btn'):
            _label_for_fg("non_decision_makers", self.ndm_mute_btn)
        if hasattr(self, 'impact_mute_btn'):
            sel = self.impact_listbox.curselection()
            ivs = self.project_data.get('impact_variables', []) or []
            if not sel or sel[0] >= len(ivs):
                self.impact_mute_btn.configure(text="Mute", state="disabled")
            else:
                muted = self._is_impact_muted(ivs[sel[0]])
                self.impact_mute_btn.configure(text="Unmute" if muted else "Mute", state="normal")

    def _set_widget_tree_state(self, widget, enabled):
        """Recursively enable/disable all leaf widgets that support a 'state' option."""
        target = "normal" if enabled else "disabled"
        for child in widget.winfo_children():
            try:
                child.configure(state=target)
            except tk.TclError:
                # Some containers (Frame, LabelFrame) don't support state — descend.
                pass
            self._set_widget_tree_state(child, enabled)

    def toggle_mute_fg(self, category):
        listbox = self._listbox_for(category)
        sel = listbox.curselection()
        if not sel:
            messagebox.showwarning("No Selection",
                                   "Please select a Functional Group from the list.")
            return
        fgs = self.project_data.get(category, []) or []
        if sel[0] >= len(fgs):
            return
        fg_entry = fgs[sel[0]]
        fg_entry['muted'] = not self._is_fg_muted(fg_entry)
        if not fg_entry['muted']:
            # Remove the key entirely when active to keep YAML tidy.
            fg_entry.pop('muted', None)
        self._mark_dirty()
        # Refresh all views that depend on muted state.
        self._apply_listbox_mute_styling()
        self._refresh_mute_button_labels()
        self.refresh_matrix()
        if hasattr(self, 'refresh_inference_tab'):
            self.refresh_inference_tab()
        # If editor currently shows this FG, refresh its disabled state.
        if self.active_fg_category == category:
            self.on_fg_select(category)

    def toggle_mute_impact(self):
        sel = self.impact_listbox.curselection()
        if not sel:
            messagebox.showwarning("No Selection",
                                   "Please select an Impact Variable from the list.")
            return
        ivs = self.project_data.get('impact_variables', []) or []
        if sel[0] >= len(ivs):
            return
        iv = ivs[sel[0]]
        iv['muted'] = not self._is_impact_muted(iv)
        if not iv['muted']:
            iv.pop('muted', None)
        self._mark_dirty()
        self._apply_listbox_mute_styling()
        self._refresh_mute_button_labels()
        self.refresh_matrix()
        # Refresh the Impact Editor so it enables/disables immediately
        # following a mute/unmute toggle on the currently selected impact.
        if hasattr(self, 'impact_editor_frame'):
            self.on_impact_select()
        # Muting/unmuting changes the set of impacts shown on the Inference tab.
        if hasattr(self, 'inference_impact_frame'):
            self._refresh_inference_impact_maps()

    def _listbox_for(self, category):
        return self.fg_listbox if category == "decision_makers" else self.ndm_listbox

    def _all_fg_entries(self):
        """Return list of (category, group_id) for every FG currently in the project."""
        out = []
        for cat in ("decision_makers", "non_decision_makers"):
            for fg in self.project_data.get(cat, []) or []:
                out.append((cat, fg['group_id']))
        return out

    def _all_fg_ids(self):
        return [gid for _, gid in self._all_fg_entries()]

    def on_fg_select(self, category):
        listbox = self._listbox_for(category)
        selection = listbox.curselection()
        if not selection:
            return
        # Deselect the other listbox to avoid ambiguity
        other = self.ndm_listbox if category == "decision_makers" else self.fg_listbox
        other.selection_clear(0, "end")
        self.active_fg_category = category

        idx = selection[0]
        fgs = self.project_data.get(category, [])
        if idx >= len(fgs):
            return
        fg_entry = fgs[idx]
        fg_id = fg_entry['group_id']
        # Section 375: the library's biology with the project's site values.
        config = self._merged_spec(fg_id) or {}
        is_muted = self._is_fg_muted(fg_entry)

        # initial_biomass range is a per-project FG override (not a library field).
        # Read min/max from the project FG entry, with backward compatibility for
        # legacy scalar `initial_biomass` (treated as min == max).
        init_min_val, init_max_val = self._read_initial_biomass_range(fg_entry, fg_id)
        # Section 274: the project's re-anchor list.
        self.reanchor_vars["dm" if category == "decision_makers" else "ndm"].set(
            fg_id in self._reanchor_ids())
        # Section 308.9: the project's "Random choice" groups.
        _sv = self.spawn_vars if category == "decision_makers" else self.ndm_spawn_vars
        if "random_var" in _sv:
            _sv["random_var"].set(fg_id in self._spawn_random_ids())

        # Show the editor matching the FG category, hide the other.
        if category == "decision_makers":
            self.ndm_editor_frame.pack_forget()
            if not self.editor_frame.winfo_ismapped():
                self.editor_frame.pack(fill="x", padx=10, pady=5)
            title = f"FG Editor ({self.fg_display(fg_id, include_sv=True)})"
            if is_muted:
                title += " — MUTED"
            self.editor_frame.configure(text=title)
            for key, var in self.prop_vars.items():
                if key == "initial_biomass_min":
                    var.set("" if init_min_val is None else str(init_min_val))
                    continue
                if key == "initial_biomass_max":
                    var.set("" if init_max_val is None else str(init_max_val))
                    continue
                # Default 0.5 för DM extinction-tröskelfaktorn när fältet
                # saknas i YAML (matchar FunctionalGroup-defaulten och
                # gör att befintliga project-filer får rimligt förvalt
                # värde i Entry:t utan att en tom sträng visas).
                if key == "extinction_threshold_factor" and key not in config:
                    var.set("0.5")
                    continue
                if key == "current_response":
                    var.set(f"{self._effective_current_response(config, True):g}")
                    continue
                if key == "appetite":
                    # Section 240: "gate" (or absent) is shown empty.
                    val = config.get(key, "")
                    var.set("" if val in (None, "", "gate") else str(val))
                    continue
                if key == "attack_choice":
                    # Section 265: "learned" (or absent) is shown empty.
                    val = config.get(key, "")
                    var.set("" if val in (None, "", "learned") else str(val))
                    continue
                if key == "metabolism_t_ref":
                    # "annual_mean" (or absent) is shown as an empty field.
                    val = config.get(key, "")
                    var.set("" if val in (None, "", "annual_mean") else str(val))
                    continue
                if key == "outside_entry":
                    # Section 246: edge segments as "west, north:0-0.5".
                    var.set(self._entry_text(config.get(key)))
                    continue
                if key == "outside_entry_residents":
                    # Section 364: shown as "true", absent / false as empty.
                    var.set("true" if config.get(key) is True else "")
                    continue
                if key == "outside_entry_depth_table":
                    # Section 349: rows as "depth: weight, ...".
                    var.set(", ".join(f"{float(r['depth_m']):g}: {float(r['weight']):g}"
                                      for r in (config.get(key) or []) if isinstance(r, dict)))
                    continue
                if key == "descend_only_bed_depths":
                    # Section 349: the class edges as "100, 150, 250".
                    var.set(", ".join(f"{float(v):g}" for v in (config.get(key) or [])))
                    continue
                if key == "member_species":
                    var.set(self._members_text(config.get(key)))
                    continue
                if key == "relocation_speed":
                    var.set(self._speed_text(config.get(key)))
                    continue
                if key == "reserve_reference_fill":
                    # Section 140: shown only while the reserve is eaten
                    # (prey_includes_reserve); the engine's default fill 0.5.
                    if config.get("prey_includes_reserve", False):
                        fill = config.get(key)
                        var.set("0.5" if fill in (None, "") else str(fill))
                    else:
                        var.set("")
                    continue
                val = config.get(key, "")
                if isinstance(var, tk.BooleanVar):
                    var.set(bool(val))
                elif isinstance(val, (list, tuple)):
                    # Section 246: 12 monthly values (season, arrival fill).
                    var.set(", ".join(f"{float(v):g}" for v in val))
                else:
                    var.set(str(val))
            self._set_juvenile_fields(config.get("juvenile_stage")
                                      if isinstance(config, dict) else None)
            self._set_set_point_fields(config.get("reserve_set_point")
                                       if isinstance(config, dict) else None)
            self._set_spawning_field(config.get("spawning")
                                     if isinstance(config, dict) else None)
        else:
            self.editor_frame.pack_forget()
            if not self.ndm_editor_frame.winfo_ismapped():
                self.ndm_editor_frame.pack(fill="x", padx=10, pady=5)
            title = f"FG Editor ({self.fg_display(fg_id, include_sv=True)})"
            if is_muted:
                title += " — MUTED"
            self.ndm_editor_frame.configure(text=title)
            for key, var in self.ndm_prop_vars.items():
                if key == "water_layer":
                    # Section 180: absent = the mixed layer.
                    val = config.get(key, "")
                    var.set("" if val in (None, "", "mixed") else str(val))
                    continue
                if key == "initial_biomass_min":
                    var.set("" if init_min_val is None else str(init_min_val))
                    continue
                if key == "initial_biomass_max":
                    var.set("" if init_max_val is None else str(init_max_val))
                    continue
                if key == "current_response":
                    var.set(f"{self._effective_current_response(config, False):g}")
                    continue
                if key == "member_species":
                    var.set(self._members_text(config.get(key)))
                    continue
                if key == "outside_depth_season":
                    # Section 295: rows as "99.9: f1, ..., f12 | 100: ...".
                    var.set(self._depth_season_text(config.get(key)))
                    continue
                val = config.get(key, "")
                if isinstance(val, (list, tuple)):
                    # Monthly light_saturation (section 138): 12 values.
                    var.set(", ".join(f"{float(v):g}" for v in val))
                    continue
                var.set(str(val))
            self._set_capacity_rows(config.get("capacity_depth_table")
                                    if isinstance(config, dict) else None)
            self._set_outside_rows(config.get("outside_depth_table")
                                   if isinstance(config, dict) else None)

        # Populate the per-FG spawn editor from config['spawn'] (or library default).
        spawn_cfg = None
        if isinstance(config, dict):
            spawn_cfg = config.get("spawn")
        if not isinstance(spawn_cfg, dict):
            lib_entry = self.global_library.get("species_definitions", {}).get(fg_id, {})
            if isinstance(lib_entry, dict):
                spawn_cfg = lib_entry.get("spawn")
        spawn_store = self.spawn_vars if category == "decision_makers" else self.ndm_spawn_vars
        self._populate_spawn_editor(spawn_store, spawn_cfg or {})

        # Disable all editor widgets when the FG is muted (values are still
        # visible/read-only). Active FGs get the editor enabled normally.
        active_editor = self.editor_frame if category == "decision_makers" else self.ndm_editor_frame
        active_spawn = self.spawn_frame if category == "decision_makers" else self.ndm_spawn_frame
        self._set_widget_tree_state(active_editor, not is_muted)
        self._set_widget_tree_state(active_spawn, not is_muted)
        # growth_rate is read-only while it is derived from r_max.
        self._update_editor_growth_display()
        # Keep mute-button labels in sync with the freshly selected row.
        self._refresh_mute_button_labels()

    def _set_juvenile_fields(self, block):
        """Fill the Juvenile Stage rows from a library block (or clear)."""
        def fmt(values):
            if isinstance(values, (list, tuple)):
                return ", ".join(f"{float(v):g}" for v in values)
            return "" if values in (None, "") else f"{float(values):g}"
        block = block if isinstance(block, dict) else {}
        self.juvenile_vars["juvenile_growth_ratio"].set(fmt(block.get("growth_ratio")))
        self.juvenile_vars["juvenile_graduation_rate"].set(fmt(block.get("graduation_rate")))
        self.juvenile_vars["juvenile_recruitment"].set(fmt(block.get("recruitment")))
        self.juvenile_vars["juvenile_start_share"].set(fmt(block.get("start_share")))
        sel = block.get("fishing_selectivity") or {}
        self.juvenile_vars["juvenile_fishing_selectivity"].set(
            ", ".join(f"{k} = {float(v):g}" for k, v in sel.items()))
        self.juvenile_vars["juvenile_recruit_import"].set(fmt(block.get("recruit_import")))
        self.juvenile_vars["juvenile_adult_import"].set(fmt(block.get("adult_import")))
        self.juvenile_vars["juvenile_emigration"].set(fmt(block.get("emigration")))
        self.juvenile_vars["juvenile_natural_mortality"].set(fmt(block.get("natural_mortality")))
        self.juvenile_vars["juvenile_stage_growth"].set(bool(block.get("stage_growth", False)))
        self.juvenile_vars["juvenile_outside_exchange"].set(bool(block.get("outside_exchange", False)))
        rows = block.get("recruit_depth_table") or []
        self.juvenile_vars["juvenile_recruit_depth_table"].set(", ".join(
            f"{float(r['depth_m']):g}: {float(r['weight']):g}" for r in rows
            if isinstance(r, dict)))

    def _set_set_point_fields(self, block):
        """Fill the Reserve Set Point rows from a library block (or clear)."""
        block = block if isinstance(block, dict) else {}
        for key in ("depth", "member_share", "onset_day_length_h",
                    "low_day_length_h", "top_day_length_h"):
            value = block.get(key)
            self.set_point_vars[f"set_point_{key}"].set(
                "" if value in (None, "") else f"{float(value):g}")
        self.set_point_vars["set_point_observed"].set(
            "" if not block else ("1" if block.get("observed", True) else "0"))

    @staticmethod
    def _format_spawning(entries):
        """The Spawning text: one '|'-separated line per library entry."""
        def point(p):
            p = p if isinstance(p, dict) else {}
            return f"{float(p.get('day_length_h', 0.0)):g}{'+' if p.get('rising') else '-'}"
        lines = []
        for e in entries if isinstance(entries, list) else []:
            if not isinstance(e, dict):
                continue
            days = e.get("spawning_days")
            lines.append(" | ".join([
                str(e.get("name", "")),
                *(f"{float(e.get(k, 0.0)):g}" for k in (
                    "share", "gamete_energy", "reserve_share", "fast_cut", "fast_loss")),
                "-" if days in (None, "") else f"{float(days):g}",
                point(e.get("spawn_start")), point(e.get("spawn_end"))]))
        return "\n".join(lines)

    def _set_spawning_field(self, entries):
        """Fill the Spawning text from a library list (or clear it)."""
        self.spawning_text.delete("1.0", "end")
        text = self._format_spawning(entries)
        if text:
            self.spawning_text.insert("1.0", text)

    @staticmethod
    def _collect_spawning_block(text, appetite):
        """``(entries, error)`` from the Spawning text: ``(None, None)`` =
        no spawning. Checked with the engine's own reader
        (spawning.settings)."""
        from lib.world import spawning as _spawning
        entries = []
        for n, raw in enumerate(str(text or "").splitlines(), start=1):
            if not raw.strip():
                continue
            parts = [p.strip() for p in raw.split("|")]
            if len(parts) != 9:
                return None, (f"Spawning line {n}: need 9 fields separated by '|' "
                              f"(got {len(parts)})")
            try:
                entry = {"name": parts[0]}
                for key, value in zip(("share", "gamete_energy", "reserve_share",
                                       "fast_cut", "fast_loss"), parts[1:6]):
                    entry[key] = float(value)
                if parts[6] not in ("", "-"):
                    entry["spawning_days"] = float(parts[6])
                for key, value in (("spawn_start", parts[7]), ("spawn_end", parts[8])):
                    if not value or value[-1] not in "+-":
                        raise ValueError(f"{key} must end in + or -")
                    entry[key] = {"day_length_h": float(value[:-1]),
                                  "rising": value[-1] == "+"}
            except ValueError as exc:
                return None, f"Spawning line {n}: {exc}"
            if float(entry.get("spawning_days", 0.0) or 0.0).is_integer() and "spawning_days" in entry:
                entry["spawning_days"] = int(entry["spawning_days"])
            entries.append(entry)
        if not entries:
            return None, None
        try:
            _spawning.settings({"appetite": appetite, _spawning.KEY: entries})
        except ValueError as exc:
            return None, f"Spawning: {exc}"
        return entries, None

    @staticmethod
    def _collect_set_point_block(values, appetite):
        """``(block, error)`` from the Reserve Set Point rows (a dict of
        strings): ``(None, None)`` = no set point. Checked with the
        engine's own reader (set_point.settings)."""
        depth = str(values.get("set_point_depth", "") or "").strip()
        if depth in ("", "0", "0.0"):
            return None, None
        from lib.world import set_point as _set_point
        try:
            block = {"member_share": float(str(values.get("set_point_member_share", "")).strip()),
                     "depth": float(depth)}
            for key in ("onset_day_length_h", "low_day_length_h", "top_day_length_h"):
                block[key] = float(str(values.get(f"set_point_{key}", "")).strip())
        except ValueError:
            return None, ("Reserve Set Point: depth, member share and the three "
                          "day lengths must all be numbers")
        # Always written (default 1), so an Apply updates the library's key in
        # place and keeps the comments that ruamel attaches to it.
        observed = str(values.get("set_point_observed", "") or "").strip().lower()
        block["observed"] = observed not in ("0", "no", "false")
        try:
            _set_point.settings({"appetite": appetite, _set_point.KEY: block})
        except ValueError as exc:
            return None, f"Reserve Set Point: {exc}"
        return block, None

    def _site_latitude(self):
        """The project's daylight latitude, or None (section 271: the
        growth budget of a reserve set point needs the site)."""
        try:
            settings = parse_daylight_settings(self.project_data or {})
        except (ValueError, TypeError, AttributeError):
            return None
        return None if settings is None else settings.get("latitude_deg")

    @staticmethod
    def _collect_juvenile_block(values, group_id="?", species=None):
        """``(block, error)`` from the Juvenile Stage rows (a dict of
        strings; the stage-growth box a bool): ``(None, None)`` = no stage.
        The block is checked with the engine's own reader (stages.settings),
        against ``species`` (the species values being applied) for the
        section 321 cross-checks."""
        kappa = str(values.get("juvenile_growth_ratio", "") or "").strip()
        if kappa in ("", "0", "0.0"):
            return None, None

        def numbers(text):
            return [float(v) for v in str(text or "").split(",") if v.strip()]
        try:
            block = {"growth_ratio": float(kappa),
                     "graduation_rate": float(str(values.get("juvenile_graduation_rate", "")).strip()),
                     "recruitment": numbers(values.get("juvenile_recruitment")),
                     }
            start = numbers(values.get("juvenile_start_share"))
            block["start_share"] = start[0] if len(start) == 1 else start
            selectivity = {}
            for part in str(values.get("juvenile_fishing_selectivity", "") or "").split(","):
                if not part.strip():
                    continue
                name, _, number = part.partition("=")
                if not name.strip() or not number.strip():
                    raise ValueError(f"fishing selectivity '{part.strip()}': write impact = value")
                selectivity[name.strip()] = float(number)
            recruit = str(values.get("juvenile_recruit_import", "") or "").strip()
            if recruit:
                block["recruit_import"] = float(recruit)
            adults = str(values.get("juvenile_adult_import", "") or "").strip()
            if adults:
                block["adult_import"] = float(adults)
            emigration = numbers(values.get("juvenile_emigration"))
            if emigration:
                block["emigration"] = emigration
            stage_m1 = numbers(values.get("juvenile_natural_mortality"))
            if stage_m1:
                block["natural_mortality"] = stage_m1
            if bool(values.get("juvenile_stage_growth", False)):
                block["stage_growth"] = True
            if bool(values.get("juvenile_outside_exchange", False)):
                block["outside_exchange"] = True     # section 409
            depth_rows = []
            for part in str(values.get("juvenile_recruit_depth_table", "") or "").split(","):
                if not part.strip():
                    continue
                depth, _, weight = part.partition(":")
                if not depth.strip() or not weight.strip():
                    raise ValueError(f"recruit depth shape '{part.strip()}': write depth: weight")
                depth_rows.append({"depth_m": float(depth), "weight": float(weight)})
            if depth_rows:
                block["recruit_depth_table"] = depth_rows
        except ValueError as exc:
            return None, f"Juvenile Stage: {exc}"
        if selectivity:
            block["fishing_selectivity"] = selectivity
        from lib.environments.ecosystem_env import stages as _stages

        class _Probe:
            is_decision_maker = True
            params = dict(species or {}, juvenile_stage=block)
        _Probe.group_id = group_id
        try:
            _stages.settings(_Probe())
        except ValueError as exc:
            return None, str(exc)
        return block, None

    # Optional species fields whose absence and 0 mean the same thing
    # (off / module default). An empty editor field is written as 0.0,
    # which must not add these keys to an entry that never had them.
    OPTIONAL_ZERO_KEYS = frozenset({
        "m1_visual_share", "m1_tactile_share", "depth_risk_ratio",
        "hide_reference", "light_saturation", "light_reference_day",
        "metabolism_q10", "nutrient_half_saturation", "nutrient_yield",
        "grazing_regeneration", "stress_loss_max", "stress_loss_shape",
        "stress_regeneration", "growth_efficiency", "excretion_regeneration",
        "grazing_q10", "grazing_t_ref", "ingestion_q10", "growth_q10",
        "income_growth_kappa", "material_growth_share", "feeding_season_months",
        "regional_carrying_capacity",
        "mortality_regeneration", "egestion_regeneration",
        "natural_mortality", "exposed_share", "refuge_exchange_rate",
        "outside_density", "outside_exchange_rate",
        "sda_fraction", "growth_cost", "somatic_production", "ashore_share",
        "growth_reference_fill",
    })

    @staticmethod
    def _same_derived(old, new):
        """True when a stored derived growth_rate shows as ``new`` at the
        editor's 6 digits: the loader re-derives it, so a value written with
        more digits is kept rather than rounded on every Apply."""
        try:
            return old is not None and float(f"{float(old):.6g}") == new
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _same_value(old, new):
        """True when writing ``new`` over ``old`` would change nothing.

        Numbers compare by value, so ``0.10`` in the file is not rewritten
        as ``0.1`` just because the field was re-read.
        """
        if isinstance(old, bool) or isinstance(new, bool):
            return old == new
        try:
            return float(old) == float(new)
        except (TypeError, ValueError):
            return old == new

    @classmethod
    def _update_mapping(cls, target, values):
        """Make the mapping ``target`` equal ``values`` in place.

        Unchanged values are left alone, so the comments a ruamel
        round-trip document hangs on them survive (a rebuilt block lost
        them) and ``7.80`` is not rewritten as ``7.8``. Nested mappings
        are updated the same way; keys not in ``values`` are removed.
        """
        for key in [k for k in target if k not in values]:
            del target[key]
        for key, value in values.items():
            old = target.get(key)
            if isinstance(value, dict) and isinstance(old, dict):
                cls._update_mapping(old, value)
                continue
            if (isinstance(value, (list, tuple)) and isinstance(old, (list, tuple))
                    and len(old) == len(value)
                    and all(cls._same_value(o, v) for o, v in zip(old, value))):
                continue
            if (key in target and not isinstance(value, (dict, list, tuple))
                    and not isinstance(old, (dict, list, tuple))
                    and cls._same_value(old, value)):
                continue
            target[key] = value

    def _merge_species_entry(self, target, config, original_keys, is_dm):
        """Write ``config`` into the library entry ``target`` in place.

        The library is a ruamel round-trip document: comments live on the
        mapping object, so replacing it with a plain dict (as the editor
        used to) dropped every comment of the edited group. Only changed
        values are assigned, and optional fields still at their default
        are not added (see OPTIONAL_ZERO_KEYS; ``current_response`` at the
        engine's default for the group kind likewise).
        """
        for key, value in config.items():
            if key not in original_keys:
                if key in self.OPTIONAL_ZERO_KEYS and self._same_value(0.0, value):
                    continue
                if key == "current_response" and self._same_value(
                        0.0 if is_dm else 1.0, value):
                    continue
            if key in target and self._same_value(target[key], value):
                continue
            target[key] = value

    def apply_fg_changes(self):
        category = self.active_fg_category
        if category is None:
            messagebox.showwarning("No Selection", "Please select a Functional Group from the list.")
            return
        listbox = self._listbox_for(category)
        selection = listbox.curselection()
        if not selection:
            messagebox.showwarning("No Selection", "Please select a Functional Group from the list.")
            return
        idx = selection[0]
        fgs = self.project_data.get(category, [])
        if idx >= len(fgs):
            return
        fg_id = fgs[idx]['group_id']
        if self._is_fg_muted(fgs[idx]):
            messagebox.showinfo(
                "Muted",
                "This FG is muted. Unmute it before editing its properties.",
            )
            return
        # Preserve existing display_name and is_decision_maker flag.
        # The flag is driven by which list the FG belongs to, not by a checkbox.
        existing = self.current_fg_configs.get(fg_id, {})
        display_name = existing.get("display_name") if isinstance(existing, dict) else None
        if not display_name:
            display_name = self.global_library.get("species_definitions", {}).get(fg_id, {}).get("display_name", fg_id)
        is_dm = (category == "decision_makers")
        # Section 375: the checks below see the library's biology with the
        # project's site values over it, as the loader does; the split back
        # to the two files is made after the merge.
        existing = self._merged_spec(fg_id) or existing
        # Start from existing config so we preserve fields not shown in the active editor.
        config = dict(existing) if isinstance(existing, dict) else {}
        config["display_name"] = display_name
        config["is_decision_maker"] = is_dm

        prop_vars = self.prop_vars if is_dm else self.ndm_prop_vars
        # initial_biomass range captured separately; stored per-project, not in library.
        initial_biomass_min_val = None
        initial_biomass_max_val = None
        for key, var in prop_vars.items():
            val = var.get()
            if key in ("initial_biomass_min", "initial_biomass_max"):
                # Per-project FG override (positive integers only); do not write to library.
                parsed = None
                if val not in (None, ""):
                    try:
                        parsed = int(val)
                        if parsed < 0:
                            parsed = None
                    except (TypeError, ValueError):
                        parsed = None
                if key == "initial_biomass_min":
                    initial_biomass_min_val = parsed
                else:
                    initial_biomass_max_val = parsed
                continue
            if isinstance(var, tk.BooleanVar):
                config[key] = val
            elif key == "metabolism_t_ref" and val in (None, ""):
                # Empty = the library's Resting Metabolism is the annual
                # mean (section 143); only meaningful with a Q10, so a
                # group without one does not get the key.
                try:
                    q10 = float(prop_vars["metabolism_q10"].get() or 0.0)
                except (KeyError, TypeError, ValueError):
                    q10 = 0.0
                if q10 > 0.0 and q10 != 1.0:
                    config[key] = "annual_mean"
            elif key in ("exposed_share", "refuge_exchange_rate"):
                # Benthic refuge (section 223.12): an empty or 0 Exposed
                # Share means no refuge, and neither key is written; the
                # pair is checked once both fields are read, below.
                try:
                    config[key] = float(val) if val not in (None, "") else 0.0
                except (TypeError, ValueError):
                    messagebox.showerror(
                        "Invalid value",
                        f"Field '{key}' is not a valid number: {val!r}. "
                        "No changes were saved.")
                    return
            elif key == "member_species":
                members, error = self._parse_members(val)
                if error:
                    messagebox.showerror(
                        "Invalid value", f"Member species: {error}. No changes were saved.")
                    return
                if members is None:
                    config.pop(key, None)
                elif not (isinstance(config.get(key), (list, tuple))
                          and self._same_members(config[key], members)):
                    config[key] = self._flow_members(members)
            elif key == "relocation_speed":
                # Section 276: a speed, or [share, speed] members.
                speed, error = self._parse_speed(val)
                if error:
                    messagebox.showerror(
                        "Invalid value", f"Relocation speed: {error}. No changes were saved.")
                    return
                if speed is None:
                    config.pop(key, None)
                elif not self._same_speed(config.get(key), speed):
                    config[key] = self._flow_speed(speed)
            elif key == "reserve_reference_fill":
                # Section 140: empty = the lean body only (no reserve eaten).
                text = str(val or "").strip()
                if not text:
                    config.pop("prey_includes_reserve", None)
                    config.pop(key, None)
                    continue
                try:
                    fill = float(text)
                except ValueError:
                    fill = float("nan")
                if not 0.0 <= fill <= 1.0:
                    messagebox.showerror(
                        "Invalid value",
                        "Reserve eaten with the prey: a reference fill in [0, 1], "
                        "or empty for the lean body only. No changes were saved.")
                    return
                config["prey_includes_reserve"] = True
                if not self._same_value(config.get(key), fill):
                    config[key] = fill
            elif key == "appetite":
                # Section 240: 'gate' is the default and is not written.
                form = str(val or "").strip().lower()
                if form in ("", "gate", "0", "0.0"):
                    config.pop(key, None)
                elif form == "reserve_room":
                    config[key] = form
                else:
                    messagebox.showerror(
                        "Invalid value",
                        "Appetite: 'gate' (or empty) or 'reserve_room'. "
                        "No changes were saved.")
                    return
            elif key == "attack_choice":
                # Section 265: 'learned' is the default and is not written.
                form = str(val or "").strip().lower()
                if form in ("", "learned", "0", "0.0"):
                    config.pop(key, None)
                elif form == "fixed":
                    config[key] = form
                else:
                    messagebox.showerror(
                        "Invalid value",
                        "Attack choice: 'learned' (or empty) or 'fixed'. "
                        "No changes were saved.")
                    return
            elif key == "water_layer":
                # Section 180: 'mixed' is the default and is not written.
                layer = str(val or "").strip().lower()
                if layer in ("", "mixed", "0", "0.0"):
                    config.pop(key, None)
                elif layer == "subsurface":
                    config[key] = layer
                else:
                    messagebox.showerror(
                        "Invalid value",
                        "Water Layer: 'mixed' (or empty) or 'subsurface'. "
                        "No changes were saved.")
                    return
            elif key == "outside_fill":
                # Section 246: 12 arrival fills in [0, 1]; checked with the
                # rest of the pool below. Empty = none (the key is removed).
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                try:
                    config[key] = [float(v) for v in text.split(",") if v.strip()]
                except ValueError:
                    messagebox.showerror(
                        "Invalid value",
                        "Arrival Fill: 12 numbers in [0, 1] (Jan..Dec) separated by "
                        "commas. No changes were saved.")
                    return
            elif key == "start_fill":
                # Section 247: 12 fills in [0, 1] (FunctionalGroup's parser).
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                from lib.world.functional_group import parse_start_fill
                try:
                    config[key] = parse_start_fill(
                        {key: [float(v) for v in text.split(",") if v.strip()],
                         "is_decision_maker": True}, fg_id)
                except ValueError:
                    messagebox.showerror(
                        "Invalid value",
                        "Start Fill: 12 numbers in [0, 1] (Jan..Dec) separated by "
                        "commas. No changes were saved.")
                    return
            elif key == "outside_depth_season":
                # Section 295: checked with the rest of the pool below.
                rows, error = self._parse_depth_season_text(val)
                if error:
                    messagebox.showerror("Invalid value",
                                         f"Outside Depth Season: {error}. No changes were saved.")
                    return
                if rows is None:
                    config.pop(key, None)
                else:
                    config[key] = rows
            elif key == "energy_season":
                # Section 295: 12 factors, mean ~1 (prey_energy.parse); empty = constant.
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                from lib.environments.ecosystem_env import prey_energy as _prey_energy
                try:
                    config[key] = _prey_energy.parse(
                        {key: [float(v) for v in text.split(",") if v.strip()],
                         "is_decision_maker": is_dm}, fg_id)
                except ValueError as exc:
                    messagebox.showerror("Invalid value",
                                         f"Energy Season: {exc}. No changes were saved.")
                    return
            elif key == "outside_entry_residents":
                # Section 364: "true" keeps the key, empty / false removes it.
                from lib.environments.ecosystem_env import open_pool as _open_pool
                try:
                    on = _open_pool.parse_residents(str(val or "").strip(), fg_id)
                except ValueError as exc:
                    messagebox.showerror("Invalid value",
                                         f"Arrivals join the residents: {exc}. No changes were saved.")
                    return
                if on:
                    config[key] = True
                else:
                    config.pop(key, None)
            elif key == "outside_entry_depth_table":
                # Section 349: "depth: weight, ..."; empty removes the key.
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                try:
                    rows = []
                    for part in text.split(","):
                        if not part.strip():
                            continue
                        depth, _, weight = part.partition(":")
                        if not depth.strip() or not weight.strip():
                            raise ValueError(f"'{part.strip()}': write depth: weight")
                        rows.append({"depth_m": float(depth), "weight": float(weight)})
                except ValueError as exc:
                    messagebox.showerror("Invalid value",
                                         f"Entry by bed depth: {exc}. No changes were saved.")
                    return
                config[key] = rows
            elif key == "descend_only_bed_depths":
                # Section 349: increasing class edges > 0 m (habitat.parse_descend_edges); empty = off.
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                from lib.world import habitat as _habitat
                try:
                    edges = _habitat.parse_descend_edges(
                        {key: [v.strip() for v in text.split(",") if v.strip()]}, fg_id)
                except ValueError as exc:
                    messagebox.showerror("Invalid value",
                                         f"Descend-only bed classes: {exc}. No changes were saved.")
                    return
                config[key] = [float(v) for v in edges]
            elif key == "outside_entry":
                rows, error = self._parse_entry_text(val)
                if error:
                    messagebox.showerror("Invalid value",
                                         f"Entry Edges: {error}. No changes were saved.")
                    return
                if rows is None:
                    config.pop(key, None)
                else:
                    config[key] = rows
            elif key == "outside_season":
                # Section 245: 12 monthly factors of the outside density;
                # empty = flat (the key is removed below).
                text = str(val or "").strip()
                if not text:
                    config.pop(key, None)
                    continue
                try:
                    values = [float(v) for v in text.split(",") if v.strip()]
                except ValueError:
                    values = []
                if len(values) != 12 or min(values) < 0.0:
                    messagebox.showerror(
                        "Invalid value",
                        "Outside Season: 12 factors >= 0 (Jan..Dec) separated "
                        "by commas, or empty. No changes were saved.")
                    return
                config[key] = values
            elif key == "light_saturation" and "," in str(val):
                # 12 monthly I_k values, Jan..Dec (section 138).
                try:
                    values = [float(v) for v in str(val).split(",") if v.strip()]
                except ValueError:
                    values = []
                if len(values) != 12 or min(values) <= 0.0:
                    messagebox.showerror(
                        "Invalid value",
                        "Light Saturation: one number, or 12 positive "
                        "monthly values (Jan..Dec) separated by commas. "
                        "No changes were saved.")
                    return
                config[key] = values
            else:
                raw_val = val
                if (raw_val in (None, "") and key != "current_response"
                        and (not isinstance(existing, dict) or existing.get(key) is None)):
                    # An empty field on a key the library leaves unset keeps
                    # it unset: 0.0 would replace the engine's own default
                    # (an open pool had max_carrying_capacity 0.0 written).
                    continue
                if raw_val in (None, ""):
                    # Empty field → treat as 0.0 (legacy behaviour for
                    # optional numeric fields), but External Forces has a
                    # per-kind default: an emptied field must not anchor a
                    # drifter (section 259).
                    config[key] = (self._effective_current_response({}, is_dm)
                                   if key == "current_response" else 0.0)
                else:
                    try:
                        config[key] = float(raw_val)
                    except (TypeError, ValueError):
                        messagebox.showerror(
                            "Invalid value",
                            f"Field '{key}' is not a valid number: {raw_val!r}.\n\n"
                            "Use '.' as decimal separator (e.g. 1.5, not 1,5). "
                            "No changes were saved.",
                        )
                        return
                # The field shows growth_rate at 6 digits; an untouched field
                # keeps the stored value instead of rounding it.
                if (key == "growth_rate" and isinstance(existing, dict)
                        and self._same_derived(existing.get(key), config[key])):
                    config[key] = existing[key]
                # Clamp movement_speed to a physical maximum of 1.0 cell/tick
                if key == "movement_speed":
                    if config[key] > 1.0:
                        config[key] = 1.0
                        var.set("1.0")
                # Clamp maintenance level (u_X) to [0, 1].
                if key == "maintenance_level":
                    if config[key] < 0.0:
                        config[key] = 0.0
                        var.set("0.0")
                    elif config[key] > 1.0:
                        config[key] = 1.0
                        var.set("1.0")
                # Clamp the external-force share to [0, 1]. 0 = anchored,
                # 1 = carried by the whole flow.
                if key == "current_response":
                    if config[key] < 0.0:
                        config[key] = 0.0
                        var.set("0")
                    elif config[key] > 1.0:
                        config[key] = 1.0
                        var.set("1")
                # Clamp indivisible weight to [0, 10000] kg. 0 = continuous.
                if key == "min_split_biomass":
                    if config[key] < 0.0:
                        config[key] = 0.0
                        var.set("0.0")
                    elif config[key] > 10000.0:
                        config[key] = 10000.0
                        var.set("10000.0")

        # Validate biomass range: both must be set together, and max >= min.
        if (initial_biomass_min_val is None) != (initial_biomass_max_val is None):
            messagebox.showwarning(
                "Invalid Biomass Range",
                "Both Min and Max for 'Initial Total Biomass Range (ton)' must be set, or both left empty.",
            )
            return
        if (
            initial_biomass_min_val is not None
            and initial_biomass_max_val is not None
            and initial_biomass_max_val < initial_biomass_min_val
        ):
            messagebox.showwarning(
                "Invalid Biomass Range",
                "'Max' must be greater than or equal to 'Min' for the Initial Total Biomass Range.",
            )
            return

        # Strip initial_biomass* from library-bound config; it lives on the
        # project FG entry only.
        config.pop("initial_biomass", None)
        config.pop("initial_biomass_min", None)
        config.pop("initial_biomass_max", None)

        # satiation_scale was removed (section 130): the hunger gate is
        # h = 1 - s for every FG. Drop a stale key from older libraries.
        config.pop("satiation_scale", None)

        # Section 245: an open pool (Outside Density > 0) needs an exchange
        # rate; 0 / empty closes it and its keys leave the library below.
        open_pool_on = False
        outside_keys = (("outside_density", "outside_exchange_rate", "outside_season",
                         "outside_fill", "outside_entry", "outside_entry_depth_table",
                     "outside_entry_residents") if is_dm else
                        ("outside_density", "outside_exchange_rate", "outside_season",
                         "outside_depth_season"))
        try:
            density = float(config.get("outside_density", 0.0) or 0.0)
            rate = float(config.get("outside_exchange_rate", 0.0) or 0.0)
        except (TypeError, ValueError):
            density, rate = 0.0, 0.0
        open_pool_on = density > 0.0
        if open_pool_on and not rate > 0.0:
            messagebox.showerror(
                "Invalid value",
                "Outside Exchange Rate: above 0 for an open pool (Outside "
                "Density > 0). No changes were saved.")
            return
        # Section 274: a group whose level an outside exchange sets cannot
        # be re-anchored (the loader refuses it).
        reanchor_on = bool(self.reanchor_vars["dm" if is_dm else "ndm"].get())
        if reanchor_on and open_pool_on:
            messagebox.showerror(
                "Invalid value",
                "Re-anchor after warm-up: not for a group with an Outside Density "
                "(its level is set by the exchange; re-anchoring would restart the "
                "relaxation at every scored start). No changes were saved.")
            return
        if open_pool_on:
            # Sections 245, 246: the runtime's own checks (season mean,
            # arrival fills, entry edges, a migrating DM's exclusions).
            from lib.environments.ecosystem_env import open_pool
            try:
                open_pool.parse(dict(config, is_decision_maker=is_dm), fg_id)
            except ValueError as exc:
                messagebox.showerror("Invalid open pool",
                                     f"{exc}\n\nNo changes were saved.")
                return
        else:
            for key in outside_keys:
                config.pop(key, None)

        # r_max > 0 makes growth_rate derived (lib/world/growth_budget.py):
        # overwrite the field with the budget over the APPLIED predation
        # matrix and the active project FGs. r_max = 0 keeps the legacy
        # hand-set growth_rate and is not stored - except for an open pool
        # (section 245), derived with r_max 0. A group that pays its
        # measured gross production (Gross production, sections 250, 306)
        # has no r_max at all, migrating or not: its budget refuses one, the
        # library keeps the key out, and its g is derived here as well.
        try:
            somatic_on = float(config.get("somatic_production", 0.0) or 0.0) > 0.0
        except (TypeError, ValueError):
            somatic_on = False
        if open_pool_on and not somatic_on:
            config["r_max"] = 0.0
        elif somatic_on:
            config.pop("r_max", None)
        if (not open_pool_on and not somatic_on
                and not float(config.get("r_max", 0.0) or 0.0)):
            config.pop("r_max", None)
        else:
            budget = growth_budget(
                fg_id, self._merged_species_defs(),
                self.global_library.get("interaction_definitions", {}) or {},
                active_predators=self._active_project_fg_ids(), species=config,
                latitude_deg=self._site_latitude())
            if budget is None or budget.error:
                messagebox.showerror(
                    "Invalid growth budget",
                    (budget.describe() if budget is not None else fg_id)
                    + "\n\nNo changes were saved.")
                return
            new_g = float(f"{budget.growth_rate:.6g}")
            if not self._same_derived(config.get("growth_rate"), new_g):
                config["growth_rate"] = new_g
            prop_vars["growth_rate"].set(f"{new_g:.6g}")
            if open_pool_on and not is_dm:
                from lib.environments.ecosystem_env import open_pool
                error = open_pool.stability_error(
                    budget.growth_rate, config["outside_exchange_rate"], fg_id)
                if error:
                    messagebox.showerror("Invalid open pool",
                                         error + "\n\nNo changes were saved.")
                    return

        # Capacity by depth (section 207): NDM editor only. No rows = no
        # table, so the scalar Max Carrying Capacity applies.
        if not is_dm:
            table, table_error = self._collect_capacity_table()
            if table_error:
                messagebox.showerror(
                    "Invalid Capacity by Depth",
                    table_error + "\n\nNo changes were saved.")
                return
            if table is None:
                config.pop("capacity_depth_table", None)
            else:
                config["capacity_depth_table"] = table
            # Section 245: the open pool's depth shape.
            out_table, out_error = self._collect_outside_table()
            if out_error:
                messagebox.showerror(
                    "Invalid Outside Density by Depth",
                    out_error + "\n\nNo changes were saved.")
                return
            if out_table is None or not open_pool_on:
                config.pop("outside_depth_table", None)
            else:
                config["outside_depth_table"] = out_table
            if open_pool_on and table is not None:
                messagebox.showerror(
                    "Invalid open pool",
                    "An open pool has no carrying capacity: clear Capacity by "
                    "Depth or the Outside Density. No changes were saved.")
                return

        # Capture the spawn block from the active editor. Use strict mode
        # so unparseable spawn params / ref weights surface as an error
        # dialog instead of being silently dropped or coerced to 1.0.
        spawn_store = self.spawn_vars if is_dm else self.ndm_spawn_vars
        spawn_errors = []
        spawn_dict = self._collect_spawn_dict(spawn_store, errors=spawn_errors)
        if spawn_errors:
            messagebox.showerror(
                "Invalid spawn settings",
                "The spawn editor has invalid values:\n\n  - "
                + "\n  - ".join(spawn_errors)
                + "\n\nNo changes were saved.",
            )
            return
        # Mode='uniform' with no extra params is the default → keep it omitted
        # so legacy library entries stay clean. Anything else is persisted.
        if spawn_dict.get("mode") == "uniform" and len(spawn_dict) == 1:
            config.pop("spawn", None)
        else:
            config["spawn"] = spawn_dict

        # Biological sanity gate (per mareld_resume.txt Section 23 + 67).
        # For decision makers the per-tick energy balance from a single eat
        # action is evaluated at the MAINTENANCE LEVEL u_X, not at full
        # hunger:
        #   ceiling   = 1/h (Holling ceiling; max_intake_rate if h = 0)
        #               * energy_content * assim (best prey), section 134
        #   h(u_X)    = max(0, 1 - u_X)
        #   realized  = h(u_X) * ceiling
        #   feed_cost = feeding_cost   * resting_metabolism
        #   rest_cost = resting_cost   * resting_metabolism
        #   Gate:  realized - feed_cost > 0            (break even at u_X)
        #     and  ceiling  - feed_cost > rest_cost    (legacy Section 23)
        #     and  feeding_cost >= resting_cost        (activity multiplier)
        # Evaluating only at h = 1 (the pre-Section-67 behaviour) hides the
        # failure mode where an FG passes on paper yet shrinks with
        # unlimited prey available, because h = 1 requires s_X = 0 - a
        # state the animal does not survive in. The arithmetic lives in
        # lib/world/energy_balance.py so tests assert the same formula.
        # If any blocking gate is violated, abort the apply.
        #
        # NOTE on data-integrity: ``energy_gain`` is, by definition, the prey's
        # ``energy_content`` (MJ/ton). The matrix editor under "FG Interactions"
        # only exposes ``preys_on``; it never writes ``energy_gain``. To
        # prevent silent zero-intake when a hand-edited or legacy YAML row
        # lacks ``energy_gain``, we resolve intake using the prey's
        # ``energy_content`` from ``species_definitions`` as the authoritative
        # source. Any per-interaction ``energy_gain`` override is honoured if
        # present (back-compat), but missing values no longer silently
        # collapse to 0. ``max_intake_rate`` is now a per-predator property
        # read from the FG Editor (config[...]) rather than per-interaction.
        if is_dm:
            try:
                mir = float(config.get("max_intake_rate", 0.0) or 0.0)
            except (TypeError, ValueError):
                mir = 0.0
            interactions = self.global_library.get("interaction_definitions", {}) or {}
            species_defs = self.global_library.get("species_definitions", {}) or {}
            best_intake = 0.0
            best_prey = None
            missing_energy = []  # prey_ids where energy_content is also missing
            prefix = f"{fg_id}_preys_on_"
            for key, entry in interactions.items():
                if not key.startswith(prefix):
                    continue
                if not isinstance(entry, dict) or not entry.get("preys_on"):
                    continue
                prey_id = key[len(prefix):]
                # ``energy_gain`` är legacy och kan inte längre matas in via
                # UI:t. Vi använder alltid bytets ``energy_content`` från
                # ``species_definitions`` som auktoritativ källa.
                # The prey's reserve counts when it is eaten with it
                # (prey_includes_reserve, section 140): same static
                # quality as the runtime's energy_gain_mat.
                prey_def = dict(species_defs.get(prey_id, {}) or {})
                if prey_id == fg_id:
                    prey_def.update(config)   # the values being applied
                try:
                    eg = prey_energy(prey_def)
                except ValueError:
                    eg = None
                if eg is None:
                    eg = 0.0
                    if mir > 0.0:
                        missing_energy.append(prey_id)
                # Mirror the runtime: ``energy_gain_mat`` in
                # ``lib/environments/ecosystem.py`` stores
                # ``energy_content * assimilation_factor``.
                try:
                    assim = entry.get("assimilation_factor", 1.0)
                    assim_f = float(assim) if assim not in (None, "") else 1.0
                except (TypeError, ValueError):
                    assim_f = 1.0
                assim_f = min(max(assim_f, 0.0), 1.0)
                # Section 240: the predator's SDA is netted, as in the
                # runtime's energy_gain_mat.
                try:
                    assim_f = net_assimilation(assim_f, sda_fraction(config))
                except ValueError:
                    pass
                # The pair's Holling ceiling, not the attack rate: with a
                # pair-level max_intake_rate (half-saturation, section 134)
                # a is far below the ceiling 1/h.
                try:
                    a_pair = float(entry.get("max_intake_rate", mir) or mir)
                except (TypeError, ValueError):
                    a_pair = mir
                try:
                    h_pair = float(entry.get("handling_time", 0.0) or 0.0)
                except (TypeError, ValueError):
                    h_pair = 0.0
                intake = intake_ceiling(a_pair, h_pair) * eg * assim_f
                if intake > best_intake:
                    best_intake = intake
                    best_prey = prey_id
            if missing_energy:
                messagebox.showinfo(
                    "Missing Energy Data",
                    (
                        f"Cannot evaluate energy balance for '{fg_id}': the "
                        f"following prey species have neither an explicit "
                        f"'energy_gain' on the interaction nor an "
                        f"'energy_content' in species_definitions:\n  "
                        + ", ".join(missing_energy)
                        + "\n\nLibrary and project entry have NOT been "
                        "updated. Set 'energy_content' on each prey FG "
                        "(FG Editor → Energy Content) before applying."
                    ),
                )
                return
            balance = evaluate_energy_balance(
                fg_id,
                intake_ceiling=best_intake,
                resting_metabolism=config.get("resting_metabolism", 0.0),
                maintenance_level=config.get("maintenance_level", 0.0),
                feeding_cost=config.get("feeding_cost", 0.0),
                resting_cost=config.get("resting_cost", REFERENCE_RESTING_COST),
                movement_cost=config.get("movement_cost"),
                best_prey=best_prey,
            )
            if not balance.ok:
                messagebox.showinfo(
                    "Invalid Energy Balance",
                    (
                        f"Changes not accepted for '{fg_id}'.\n\n"
                        f"The per-tick energy balance at the maintenance "
                        f"level fails {len(balance.failures)} gate(s):\n\n"
                        + "\n\n".join(f"  - {msg}"
                                      for msg in balance.failures)
                        + "\n\n"
                        + balance.report()
                        + "\n\nLibrary and project entry have NOT been "
                        "updated. Adjust feeding_cost, resting_metabolism, "
                        "maintenance_level or max_intake_rate / the prey "
                        "energy_content."
                    ),
                )
                return
            if balance.warnings:
                if not messagebox.askokcancel(
                    "Weak Energy Balance",
                    (
                        f"'{fg_id}' passes the hard gates but is marginal:\n\n"
                        + "\n\n".join(f"  - {msg}"
                                      for msg in balance.warnings)
                        + "\n\n"
                        + balance.report()
                        + "\n\nSave anyway?"
                    ),
                ):
                    return

        # Persist initial_biomass range on the project FG entry (per-project value).
        # Always remove the legacy scalar key so projects converge on the new schema.
        fg_entry = fgs[idx]
        fg_entry.pop("initial_biomass", None)
        if initial_biomass_min_val is None or initial_biomass_max_val is None:
            fg_entry.pop("initial_biomass_min", None)
            fg_entry.pop("initial_biomass_max", None)
        else:
            fg_entry["initial_biomass_min"] = int(initial_biomass_min_val)
            fg_entry["initial_biomass_max"] = int(initial_biomass_max_val)
        # Section 274: the project's re-anchor list (written with Save Project).
        self._set_reanchor(fg_id, reanchor_on)
        # Section 308.9: the project's "Random choice" groups (Save Project).
        _sv = self.spawn_vars if is_dm else self.ndm_spawn_vars
        if "random_var" in _sv:
            self._set_spawn_random(fg_id, bool(_sv["random_var"].get()))

        # Juvenile Stage (stages.py): checked here, written after the merge
        # (in place, so the block keeps its comments).
        juvenile_block = None
        if is_dm:
            juvenile_block, juvenile_error = self._collect_juvenile_block(
                {k: v.get() for k, v in self.juvenile_vars.items()}, fg_id, species=config)
            if juvenile_error:
                messagebox.showerror("Invalid Juvenile Stage",
                                     juvenile_error + "\n\nNo changes were saved.")
                return
            config.pop("juvenile_stage", None)
        set_point_block = None
        if is_dm:
            set_point_block, set_point_error = self._collect_set_point_block(
                {k: v.get() for k, v in self.set_point_vars.items()},
                str(config.get("appetite") or "").strip().lower())
            if set_point_error:
                messagebox.showerror("Invalid Reserve Set Point",
                                     set_point_error + "\n\nNo changes were saved.")
                return
            config.pop("reserve_set_point", None)
        spawning_block = None
        if is_dm:
            spawning_block, spawning_error = self._collect_spawning_block(
                self.spawning_text.get("1.0", "end"),
                str(config.get("appetite") or "").strip().lower())
            if spawning_error:
                messagebox.showerror("Invalid Spawning",
                                     spawning_error + "\n\nNo changes were saved.")
                return
            config.pop("spawning", None)

        # Sync remaining fields with global library - in place, so the
        # entry keeps its comments and untouched number formatting.
        refuge_off = False
        if not is_dm:
            phi = float(config.get("exposed_share", 0.0) or 0.0)
            refuge_off = phi == 0.0
            if refuge_off:
                config.pop("exposed_share", None)
                config.pop("refuge_exchange_rate", None)
            elif not 0.0 < phi < 1.0:
                messagebox.showerror(
                    "Invalid value",
                    "Exposed Share: strictly between 0 and 1 (the "
                    "accessible part of the biomass), or 0 / empty for no "
                    "refuge. No changes were saved.")
                return
            elif float(config.get("refuge_exchange_rate", 0.0) or 0.0) < 0.0:
                messagebox.showerror(
                    "Invalid value",
                    "Refuge Exchange Rate: 0 or more. No changes were saved.")
                return
        if "species_definitions" not in self.global_library:
            self.global_library["species_definitions"] = {}
        species_defs = self.global_library["species_definitions"]
        target = species_defs.get(fg_id)
        if not isinstance(target, dict):
            target = {}
            species_defs[fg_id] = target
        original_keys = set(existing.keys()) if isinstance(existing, dict) else set()
        # Section 375: the library's own start pattern, kept when the
        # project entry holds the group's pattern (written back there).
        had_library_pattern = "spawn" in target
        library_pattern = target.get("spawn")
        self._merge_species_entry(target, config, original_keys, is_dm)
        # The merge only adds and updates; an emptied Capacity by Depth
        # table has to leave the library entry too.
        if not is_dm and "capacity_depth_table" not in config:
            target.pop("capacity_depth_table", None)
        # Sections 245, 246: an emptied season, depth shape, fill or entry,
        # or a closed pool, leaves the library entry too.
        for key in (("outside_density", "outside_exchange_rate", "outside_season",
                     "outside_fill", "outside_entry", "outside_entry_depth_table",
                     "outside_entry_residents") if is_dm else
                    ("outside_density", "outside_exchange_rate", "outside_season",
                     "outside_depth_table", "outside_depth_season", "energy_season")):
            if key not in config:
                target.pop(key, None)
        if is_dm and "start_fill" not in config:
            target.pop("start_fill", None)              # section 247: emptied
        for key in ("member_species", "prey_includes_reserve", "reserve_reference_fill",
                    "relocation_speed", "descend_only_bed_depths"):
            if key not in config:
                target.pop(key, None)                   # emptied fields
        if refuge_off:
            target.pop("exposed_share", None)
            target.pop("refuge_exchange_rate", None)
        if is_dm:
            if juvenile_block is None:
                target.pop("juvenile_stage", None)
            elif isinstance(target.get("juvenile_stage"), dict):
                self._update_mapping(target["juvenile_stage"], juvenile_block)
            else:
                target["juvenile_stage"] = juvenile_block
            if set_point_block is None:
                target.pop("reserve_set_point", None)
            elif isinstance(target.get("reserve_set_point"), dict):
                self._update_mapping(target["reserve_set_point"], set_point_block)
            else:
                target["reserve_set_point"] = set_point_block
            if spawning_block is None:
                target.pop("spawning", None)
            elif (self._collect_spawning_block(
                    self._format_spawning(target.get("spawning")),
                    "reserve_room")[0] != spawning_block):
                # Replaced only when changed, so an Apply that edits nothing
                # here keeps the library's list and its comments.
                target["spawning"] = spawning_block
        # Section 375: the site values leave the library entry for the
        # project's group entry (written with Save Project); an unchanged
        # value keeps its object there, and with it its comments.
        site = site_parameters.pop_site_values(target)
        site_parameters.store_site_values(fg_entry, site)
        if site_parameters.start_pattern(fg_entry) is not None:
            # The project's start pattern was shown and edited: it goes back
            # to the project entry, the library's is left as it was.
            pattern = config.get("spawn") or {"mode": "uniform"}
            if fg_entry["spawn"] != pattern:
                fg_entry["spawn"] = pattern
            if had_library_pattern:
                if target.get("spawn") is not library_pattern:
                    target["spawn"] = library_pattern
            else:
                target.pop("spawn", None)
        self.current_fg_configs[fg_id] = target

        # ``energy_gain`` är legacy och varken läses av runtime
        # (``lib/environments/ecosystem.py`` läser numera bytets
        # ``energy_content`` direkt) eller av hard-gate-validatorn ovan.
        # Auto-syncen som tidigare skrev ``energy_gain`` på varje
        # ``*_preys_on_<fg_id>``-interaktion behövs inte längre och har
        # tagits bort. Om gamla bibliotek innehåller stale ``energy_gain``-
        # värden så ignoreras de i fortsättningen.

        # Passa på att städa bort eventuella legacy ``energy_gain``-fält
        # från interaktioner på biblioteket vid varje FG-spara — då
        # konvergerar gamla YAML:er mot den nya schema-formen utan att
        # användaren behöver redigera dem för hand.
        removed_legacy = 0
        interactions = self.global_library.get("interaction_definitions", {}) or {}
        for entry in interactions.values():
            if isinstance(entry, dict) and "energy_gain" in entry:
                entry.pop("energy_gain", None)
                removed_legacy += 1

        # The FG's energy content and reserve enter its predators' ideal
        # reserve s* (section 160), so re-derive every growth_rate.
        self._sync_derived_growth_rates()

        self.save_yaml(self.global_library, self.library_path)
        # FG editor writes initial_biomass min/max and spawn block onto the
        # project FG entry — these are NOT persisted by the library save
        # above and require Save Project.
        self._mark_dirty()
        if removed_legacy:
            messagebox.showinfo(
                "Success",
                f"Updated {fg_id}. Library updated; initial biomass range and site values "
                f"saved on project entry (remember to Save Project).\n\n"
                f"Removed {removed_legacy} legacy 'energy_gain' field(s) "
                f"from interaction_definitions (runtime now reads prey "
                f"'energy_content' directly).",
            )
        else:
            messagebox.showinfo(
                "Success",
                f"Updated {fg_id}. Library updated; initial biomass range and site values "
                f"saved on project entry (remember to Save Project).",
            )

    @staticmethod
    def _parse_stage_access(text, entry, staged=True):
        """``(pair, error)`` of a Stage Access cell: ``([f_J, f_A], None)``,
        ``(None, None)`` for an empty cell, or ``(None, message)``. On a
        prey without a Juvenile Stage (``staged`` False) the pair is one
        share of the whole group, so f_J must equal f_A (section 244.9)."""
        text = str(text or "").strip()
        if not text:
            return None, None
        try:
            values = [float(v) for v in text.split(",") if v.strip()]
        except ValueError:
            values = []
        if (len(values) != 2 or not all(0.0 <= v <= 1.0 for v in values)
                or sum(values) <= 0.0):
            return None, "two values in [0, 1] (f_J, f_A), not both 0"
        if entry.get("accessible_fraction") not in (None, ""):
            return None, ("the pair has an accessible_fraction; give either "
                          "it or a stage access")
        if not staged and abs(values[0] - values[1]) > 1e-12:
            return None, ("the prey has no Juvenile Stage, so the stage access "
                          "is one share of the whole group: give f_J = f_A")
        if not staged and values[1] <= 0.0:
            return None, "the share must be above 0"
        return values, None

    @staticmethod
    def _members_text(members):
        """``member_species`` as 'name = share; ...; others[n] = share'
        (names may hold commas, so ';' separates the entries)."""
        parts = []
        for m in members or ():
            if not isinstance(m, dict):
                m = {"name": m}
            text = str(m.get("name", "")).strip()
            if m.get("count") is not None:
                text += f"[{int(m['count'])}]"
            if m.get("share") is not None:
                text += f" = {float(m['share'])!r}"
            parts.append(text)
        return "; ".join(parts)

    @staticmethod
    def _speed_text(value):
        """The Relocation speed field: '0.65', or 'share:speed, ...' for
        members (section 276)."""
        if value in (None, ""):
            return ""
        if isinstance(value, (list, tuple)):
            return ", ".join(f"{float(m[0]):g}:{float(m[1]):g}" for m in value)
        return f"{float(value):g}"

    @staticmethod
    def _parse_speed(text):
        """``(value, error)`` of the Relocation speed field: a number (m/s)
        or a list of [share, speed]; ``(None, None)`` when empty. Checked by
        the loader's own rule (``relocation.parse_speed``)."""
        from lib.world import relocation
        text = str(text or "").strip()
        if not text:
            return None, None
        try:
            if ":" in text:
                value = []
                for item in text.split(","):
                    share, sep, speed = item.partition(":")
                    if not sep:
                        return None, f"'{item.strip()}' is not share:speed"
                    value.append([float(share), float(speed)])
            else:
                value = float(text)
        except ValueError:
            return None, f"'{text}' is not a speed or a list of share:speed"
        try:
            relocation.parse_speed(value, "the speed")
        except ValueError as exc:
            return None, str(exc)
        return value, None

    @classmethod
    def _same_speed(cls, old, new):
        if isinstance(new, list):
            return (isinstance(old, (list, tuple)) and len(old) == len(new)
                    and all(isinstance(o, (list, tuple)) and len(o) == 2
                            and cls._same_value(o[0], n[0]) and cls._same_value(o[1], n[1])
                            for o, n in zip(old, new)))
        return (not isinstance(old, (list, tuple)) and old not in (None, "")
                and cls._same_value(old, new))

    @staticmethod
    def _flow_speed(value):
        """A member list as a flow-style ruamel sequence, as the library
        writes it; a number as is."""
        if not isinstance(value, list):
            return value
        try:
            from ruamel.yaml.comments import CommentedSeq
        except ImportError:
            return value
        out = CommentedSeq()
        for share, speed in value:
            row = CommentedSeq([share, speed])
            row.fa.set_flow_style()
            out.append(row)
        out.fa.set_flow_style()
        return out

    @staticmethod
    def _parse_members(text):
        """``(members, error)`` of the Member species field: a list of
        {name[, count][, share]}, ``(None, None)`` when empty. Shares are
        fractions of the group's biomass in [0, 1], at most 1 in all (1 %
        rounding allowed)."""
        text = str(text or "").strip()
        if not text:
            return None, None
        members, total = [], 0.0
        for item in text.split(";"):
            item = item.strip()
            if not item:
                continue
            name, sep, share = item.partition("=")
            name = name.strip()
            entry = {}
            if name.endswith("]") and "[" in name:
                name, _, count = name[:-1].rpartition("[")
                name = name.strip()
                try:
                    entry_count = int(count)
                except ValueError:
                    return None, f"'{item}': the count in [n] is a whole number"
                if entry_count < 1:
                    return None, f"'{item}': the count in [n] is at least 1"
            else:
                entry_count = None
            if not name:
                return None, f"'{item}' has no name"
            entry["name"] = name
            if entry_count is not None:
                entry["count"] = entry_count
            if sep:
                try:
                    value = float(share)
                except ValueError:
                    return None, f"'{item}': the share is not a number"
                if not 0.0 <= value <= 1.0:
                    return None, f"'{item}': the share is a fraction in [0, 1]"
                entry["share"] = value
                total += value
            members.append(entry)
        if total > 1.01:
            return None, f"the shares sum to {total:.3g} > 1"
        return members, None

    @staticmethod
    def _same_members(old, new):
        """True when two member lists say the same."""
        if len(old) != len(new):
            return False
        for o, n in zip(old, new):
            o = o if isinstance(o, dict) else {"name": o}
            if str(o.get("name", "")).strip() != n["name"]:
                return False
            for k in ("count", "share"):
                if (o.get(k) is None) != (n.get(k) is None):
                    return False
                if o.get(k) is not None and float(o[k]) != float(n[k]):
                    return False
        return True

    @staticmethod
    def _flow_members(members):
        """The library's one-line style per member, {name: ..., share: ...}."""
        try:
            from ruamel.yaml.comments import CommentedMap, CommentedSeq
        except ImportError:
            return members
        seq = CommentedSeq()
        for m in members:
            item = CommentedMap(m)
            item.fa.set_flow_style()
            seq.append(item)
        return seq

    @staticmethod
    def _depth_season_text(rows):
        """Section 295: ``outside_depth_season`` rows as
        '99.9: 1.42, ..., 1.42 | 100: 1, ..., 1'."""
        parts = []
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            season = ", ".join(f"{float(v):g}" for v in row.get("season") or [])
            parts.append(f"{float(row.get('depth_m', 0.0)):g}: {season}")
        return " | ".join(parts)

    @staticmethod
    def _parse_depth_season_text(text):
        """``(rows, error)`` of an Outside Depth Season field; ``(None,
        None)`` when empty. Each row 'depth: 12 factors'; the row checks
        (12 factors, mean ~1) are the runtime's (open_pool.parse_depth_season)."""
        from lib.environments.ecosystem_env import open_pool
        text = str(text or "").strip()
        if not text:
            return None, None
        rows = []
        for part in text.split("|"):
            if not part.strip():
                continue
            depth, sep, values = part.partition(":")
            if not sep:
                return None, f"'{part.strip()}' needs 'depth: 12 factors'"
            try:
                rows.append({"depth_m": float(depth),
                             "season": [float(v) for v in values.split(",") if v.strip()]})
            except ValueError:
                return None, f"'{part.strip()}': depth and factors must be numbers"
        rows.sort(key=lambda r: r["depth_m"])
        try:
            open_pool.parse_depth_season({open_pool.DEPTH_SEASON_KEY: rows})
        except ValueError as exc:
            return None, str(exc)
        return rows, None

    @staticmethod
    def _entry_text(rows):
        """Section 246: ``outside_entry`` rows as 'west, north:0-0.5'."""
        parts = []
        for row in rows or []:
            if isinstance(row, str):
                row = {"edge": row}
            if not isinstance(row, dict):
                continue
            lo, hi = float(row.get("from", 0.0)), float(row.get("to", 1.0))
            edge = str(row.get("edge", ""))
            parts.append(edge if (lo, hi) == (0.0, 1.0) else f"{edge}:{lo:g}-{hi:g}")
        return ", ".join(parts)

    @staticmethod
    def _parse_entry_text(text):
        """``(rows, error)`` of an Entry Edges field; ``(None, None)`` when
        empty. Checked with the runtime parser (open_pool.parse_entry)."""
        from lib.environments.ecosystem_env import open_pool
        text = str(text or "").strip()
        if not text:
            return None, None
        rows = []
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            edge, _, span = item.partition(":")
            row = {"edge": edge.strip().lower()}
            if span:
                lo, _, hi = span.partition("-")
                try:
                    row["from"], row["to"] = float(lo), float(hi)
                except ValueError:
                    return None, f"'{item}' is not edge or edge:from-to"
            rows.append(row)
        try:
            open_pool.parse_entry(rows)
        except ValueError as exc:
            return None, str(exc)
        return rows, None

    @staticmethod
    def _parse_depth_access(text):
        """``(rows, error)`` of a Depth Access cell: a list of {depth_m,
        factor}, ``(None, None)`` for an empty cell, or ``(None, message)``.
        Checked with the runtime's parser (section 245)."""
        from lib.environments.ecosystem_env import open_pool
        text = str(text or "").strip()
        if not text:
            return None, None
        rows = []
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            try:
                rows.append({"depth_m": float(parts[0]), "factor": float(parts[1])})
            except (IndexError, ValueError):
                return None, f"'{item}' is not depth:factor"
        try:
            open_pool._parse_rows(rows, "factor", "depth_access_table")
        except ValueError as exc:
            return None, str(exc)
        rows.sort(key=lambda r: r["depth_m"])
        return rows, None

    @staticmethod
    def _parse_pair_value(data_key, text):
        """``(value, error)`` of an optional pair cell (PAIR_OPTIONAL_KEYS):
        ``(None, None)`` for an empty cell (the key is removed), the value
        in the engine's range, or ``(None, message)``. The ranges are the
        engine's (lib/environments/ecosystem_env/interactions.py)."""
        text = str(text or "").strip()
        if not text:
            return None, None
        if data_key == "functional_response":
            if text in ("2", "3"):
                return int(text), None
            return None, "2 or 3 (empty = by diet breadth)"
        try:
            value = float(text)
        except ValueError:
            return None, f"not a number: {text!r}"
        if not math.isfinite(value):
            return None, f"not a number: {text!r}"
        if data_key == "max_intake_rate" and value < 0.0:
            return None, ">= 0 (empty = the predator's own Max Intake Rate)"
        if data_key == "accessible_fraction" and not 0.0 < value <= 1.0:
            return None, "in (0, 1] (empty = 1)"
        if data_key == "mixed_layer_reference_m" and value <= 0.0:
            return None, "> 0 m (empty = a constant attack rate)"
        if data_key == "food_threshold" and value < 0.0:
            return None, ">= 0 t/km2 (empty = none)"
        if data_key == "edibility_floor" and not 0.0 <= value <= 1.0:
            return None, "in [0, 1] (empty = no edibility term)"
        if data_key == "edibility_half_saturation_umol_l" and value <= 0.0:
            return None, "> 0 umol/l (empty = no edibility term)"
        return value, None

    @staticmethod
    def _encounter_text(value):
        """Section 275: a component list [[share, kappa], ...] as
        'share:kappa, ...' (inf for a diffuse target); '' when absent. The
        numbers round-trip exactly, so an untouched cell is not rewritten."""
        if not isinstance(value, (list, tuple)):
            return ""
        parts = []
        for item in value:
            try:
                s, k = float(item[0]), float(item[1])
            except (TypeError, ValueError, IndexError):
                return ""
            parts.append(f"{s!r}:{'inf' if math.isinf(k) else repr(k)}")
        return ", ".join(parts)

    @staticmethod
    def _parse_encounter(data_key, text):
        """``(components, error)`` of an encounter cell: a list of
        [share, kappa], ``(None, None)`` for an empty cell, or
        ``(None, message)``. Checked with the runtime's parser; the own
        cell's shares must sum to 1 (lib/config/config_loader.py)."""
        from lib.environments.ecosystem_env import encounter
        text = str(text or "").strip()
        if not text:
            return None, None
        rows = []
        for item in text.split(","):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":")
            try:
                if len(parts) != 2:
                    raise ValueError
                rows.append([float(parts[0]), float(parts[1])])
            except ValueError:
                return None, f"'{item}' is not share:kappa"
        try:
            shares, _ = encounter.parse_components(rows, data_key)
        except ValueError as exc:
            return None, str(exc)
        if data_key == "encounter_own" and abs(sum(shares) - 1.0) > 1e-6:
            return None, (f"the own cell is always entered, the shares must sum "
                          f"to 1 (got {sum(shares):.6g})")
        return rows, None

    @staticmethod
    def _same_components(old, new):
        """True when two component lists hold the same numbers."""
        if not isinstance(old, (list, tuple)) or len(old) != len(new):
            return False
        try:
            return all(len(o) == 2 and float(o[0]) == n[0] and float(o[1]) == n[1]
                       for o, n in zip(old, new))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _flow_components(rows):
        """The library's flow style for a new component list."""
        try:
            from ruamel.yaml.comments import CommentedSeq
        except ImportError:
            return rows
        seq = CommentedSeq([CommentedSeq(r) for r in rows])
        seq.fa.set_flow_style()
        for item in seq:
            item.fa.set_flow_style()
        return seq

    def apply_matrix_changes(self):
        if "interaction_definitions" not in self.global_library:
            self.global_library["interaction_definitions"] = {}
        stage_errors = []
        pair_errors = []
        # Section 275: restored if the result would be refused by the loader.
        before = copy.deepcopy(self.global_library["interaction_definitions"])

        for key, data in self.matrix_entries.items():
            if key not in self.global_library["interaction_definitions"]:
                self.global_library["interaction_definitions"][key] = {}

            stage_var = data.get("stage_access")
            stage_text = str(stage_var.get() if stage_var is not None else "").strip()
            for data_key, var in data.items():
                entry = self.global_library["interaction_definitions"][key]
                if data_key == "encounter_own":
                    # Section 275: both regions together or neither.
                    parsed, errors = {}, []
                    for enc_key in ENCOUNTER_KEYS:
                        enc_var = data.get(enc_key)
                        rows, error = self._parse_encounter(
                            enc_key, enc_var.get() if enc_var is not None else "")
                        if error:
                            errors.append(f"{enc_key}: {error}")
                        parsed[enc_key] = rows
                    if not errors and (parsed["encounter_own"] is None) != (
                            parsed["encounter_neighbour"] is None):
                        errors.append("encounter_own and encounter_neighbour go together")
                    if errors:
                        pair_errors.extend(f"{key}: {e}" for e in errors)
                        continue
                    for enc_key, rows in parsed.items():
                        if rows is None:
                            entry.pop(enc_key, None)
                        elif not self._same_components(entry.get(enc_key), rows):
                            entry[enc_key] = self._flow_components(rows)
                    continue
                if data_key == "encounter_neighbour":
                    continue
                if data_key in PAIR_OPTIONAL_KEYS:
                    value, error = self._parse_pair_value(data_key, var.get())
                    if (error is None and data_key == "accessible_fraction"
                            and value is not None and stage_text):
                        error = "the pair has a Stage Access; give either it or an accessible fraction"
                    if error is None and data_key in EDIBILITY_KEYS:
                        # Section 182: the floor and K go together.
                        other = EDIBILITY_KEYS[1 - EDIBILITY_KEYS.index(data_key)]
                        other_var = data.get(other)
                        other_set = bool(str(other_var.get() if other_var is not None
                                             else entry.get(other) or "").strip())
                        if (value is not None) != other_set:
                            error = "edibility_floor and edibility_half_saturation_umol_l go together"
                    if error:
                        pair_errors.append(f"{key}: {data_key}: {error}")
                    elif value is None:
                        entry.pop(data_key, None)
                    elif not (data_key in entry and self._same_value(entry[data_key], value)):
                        entry[data_key] = value
                    continue
                if data_key == "depth_access_table":
                    rows, error = self._parse_depth_access(var.get())
                    if error:
                        pair_errors.append(f"{key}: depth_access_table: {error}")
                    elif rows is None:
                        entry.pop("depth_access_table", None)
                    elif entry.get("depth_access_table") != rows:
                        entry["depth_access_table"] = rows
                    continue
                if data_key == "stage_access":
                    prey_id = key.split("_preys_on_", 1)[-1]
                    prey_def = (self.global_library.get("species_definitions", {})
                                or {}).get(prey_id)
                    pair, error = self._parse_stage_access(
                        var.get(), entry, staged=bool(
                            isinstance(prey_def, dict)
                            and prey_def.get("juvenile_stage")))
                    if error:
                        stage_errors.append(f"{key}: {error}")
                    elif pair is None:
                        entry.pop("stage_access", None)
                    elif not (isinstance(entry.get("stage_access"), (list, tuple))
                              and len(entry["stage_access"]) == 2
                              and all(self._same_value(o, v) for o, v in
                                      zip(entry["stage_access"], pair))):
                        entry["stage_access"] = pair
                    continue
                if isinstance(var, tk.BooleanVar):
                    if not (data_key in entry and entry[data_key] == bool(var.get())):
                        entry[data_key] = bool(var.get())
                else:
                    val_str = var.get()
                    if val_str:
                        try:
                            val = float(val_str)
                            if (data_key == "predation_mortality" and val == 0.0
                                    and data_key not in self.global_library[
                                        "interaction_definitions"][key]):
                                # Absent means 0; keep unpaired keys clean.
                                continue
                            if not (data_key in entry
                                    and self._same_value(entry[data_key], val)):
                                entry[data_key] = val
                        except ValueError:
                            pass # skip invalid
                    elif data_key in ("visibility_floor", "dark_ratio",
                                      "light_threshold_deg"):
                        # Optional override: an emptied cell must REMOVE the
                        # key so the prey FG's own default takes over again.
                        # Other data_keys keep the legacy behaviour (an
                        # empty string leaves the stored value untouched).
                        self.global_library["interaction_definitions"][key].pop(
                            data_key, None)

        # Persist impact tables (list of {value, biomass_factor, energy_factor})
        for key, table in getattr(self, "matrix_tables", {}).items():
            if key not in self.global_library["interaction_definitions"]:
                self.global_library["interaction_definitions"][key] = {}
            self.global_library["interaction_definitions"][key]["impact_table"] = [
                {
                    "value": float(row.get("value", 0.0)),
                    "biomass_factor": float(row.get("biomass_factor", 0.0)),
                    "energy_factor": float(row.get("energy_factor", 0.0)),
                }
                for row in table
            ]

        missing = self._missing_encounter_pairs()
        if missing:
            self.global_library["interaction_definitions"] = before
            messagebox.showerror(
                "Encounter observation incomplete",
                "The encounter observation (section 275) applies to every "
                "observation pair once one carries it, the diagonal included; "
                "the loader would refuse this library. Fill both Encounter "
                "matrices on (derive with research_notes/Observabilitetsparen/"
                "scripts/encounter_components.py):\n  "
                + "\n  ".join(missing)
                + "\n\nNothing was saved.")
            return

        changed = self._sync_derived_growth_rates()
        self.save_yaml(self.global_library, self.library_path)
        msg = "Updated interactions and saved to library."
        if stage_errors:
            msg += ("\n\nStage Access cells NOT saved (left as they were):\n  "
                    + "\n  ".join(stage_errors))
        if pair_errors:
            msg += ("\n\nPair cells NOT saved (left as they were):\n  "
                    + "\n  ".join(pair_errors))
        if changed:
            msg += ("\n\nDerived growth_rate updated:\n  "
                    + "\n  ".join(changed))
        messagebox.showinfo("Success", msg)

    def open_impact_table_editor(self, key, fg_id, impact_id):
        """Open a dialog to edit the impact table (value, biomass_factor, energy_factor) for (FG, impact).

        All three columns are in [0, 1]. Linear interpolation is used at lookup, clipped to
        last value at the boundaries (no extrapolation).
        """
        if not hasattr(self, "matrix_tables"):
            self.matrix_tables = {}
        current = [dict(r) for r in self.matrix_tables.get(key, [])]

        impact_name = self.global_library.get("impact_definitions", {}).get(impact_id, {}).get("display_name", impact_id)
        fg_name = self.fg_display(fg_id)

        # Look up the physical value range for this impact, set in the Impact
        # Editor (Project & FGs tab) as value_min/value_max per project.
        impact_entry = self._find_impact_entry(impact_id)
        def _coerce_f(v):
            try:
                if v is None or v == "":
                    return None
                return float(v)
            except (TypeError, ValueError):
                return None
        v_min = _coerce_f(impact_entry.get('value_min')) if impact_entry else None
        v_max = _coerce_f(impact_entry.get('value_max')) if impact_entry else None
        has_range = v_min is not None and v_max is not None and v_max >= v_min

        top = tk.Toplevel(self.root)
        top.title(f"Impact Table — {fg_name} × {impact_name}")
        top.transient(self.root)

        unit = self._impact_unit(impact_id)
        if has_range:
            info_text = (
                f"'Value' must be in [{v_min:g}, {v_max:g}] {unit} "
                f"(range set in the Impact Editor as Min/Max for this impact). "
                "'Biomass factor' and 'Energy factor' must be in [0, 1]. "
                "Linear interpolation between rows; outside the range, "
                "the nearest endpoint value is used (no extrapolation)."
            )
        else:
            info_text = (
                "'Value' range is not set for this impact — open the Impact "
                "Editor (Project & FGs tab) and set Min/Max to enable live "
                "range validation here. "
                "'Biomass factor' and 'Energy factor' must be in [0, 1]. "
                "Linear interpolation between rows; outside the range, "
                "the nearest endpoint value is used (no extrapolation)."
            )
        info = ttk.Label(top, text=info_text, wraplength=480, justify="left")
        info.pack(padx=10, pady=(10, 5), anchor="w")

        table_frame = ttk.Frame(top)
        table_frame.pack(padx=10, pady=5, fill="both", expand=True)

        headers = (f"Value ({self._impact_unit(impact_id)})", "Biomass factor", "Energy factor")
        header_help = ("impact_table_value", "impact_table_biomass_factor",
                       "impact_table_energy_factor")
        for j, h in enumerate(headers):
            hdr = ttk.Label(table_frame, text=h, font=("TkDefaultFont", 9, "bold"))
            hdr.grid(row=0, column=j, padx=4, pady=2)
            attach_help(hdr, header_help[j])

        row_vars = []  # list of (value_var, bf_var, ef_var)

        # Live validators: 'value' accepts any numeric (or partial) string; the
        # factor columns reject any intermediate string that cannot be the prefix
        # of a number in [0, 1] (so values outside the unit interval cannot even
        # be typed).
        def _validate_value(proposed):
            # Allow empty / partial inputs that could still complete to a valid
            # number; when a numeric range is set on the impact, also forbid
            # typing anything outside [v_min, v_max].
            if proposed in ("", "-", "+", ".", "-.", "+."):
                return True
            try:
                v = float(proposed)
            except ValueError:
                return False
            if has_range:
                return v_min <= v <= v_max
            return True

        def _validate_unit(proposed):
            # Allow empty / partial inputs that could still become a valid value in [0, 1].
            if proposed in ("", "."):
                return True
            try:
                v = float(proposed)
            except ValueError:
                return False
            return 0.0 <= v <= 1.0

        vcmd_value = (top.register(_validate_value), "%P")
        vcmd_unit = (top.register(_validate_unit), "%P")

        def add_row(value=0.0, bf=0.0, ef=0.0):
            r = len(row_vars) + 1
            v_var = tk.StringVar(value=f"{float(value):.4g}")
            b_var = tk.StringVar(value=f"{float(bf):.4g}")
            e_var = tk.StringVar(value=f"{float(ef):.4g}")
            for j, (cvar, cvcmd) in enumerate(((v_var, vcmd_value),
                                               (b_var, vcmd_unit),
                                               (e_var, vcmd_unit))):
                cell = ttk.Entry(table_frame, textvariable=cvar, width=10,
                                 validate="key", validatecommand=cvcmd)
                cell.grid(row=r, column=j, padx=4, pady=2)
                attach_help(cell, header_help[j])
            row_vars.append((v_var, b_var, e_var))

        for row in current:
            add_row(row.get("value", 0.0), row.get("biomass_factor", 0.0), row.get("energy_factor", 0.0))
        if not row_vars:
            add_row()

        btns = ttk.Frame(top)
        btns.pack(padx=10, pady=(2, 10), fill="x")

        def on_add_row():
            add_row()

        def on_remove_last():
            if not row_vars:
                return
            v, b, e = row_vars.pop()
            # Remove the corresponding entry widgets (last row in the grid)
            r = len(row_vars) + 1
            for col in range(3):
                w = table_frame.grid_slaves(row=r, column=col)
                for wd in w:
                    wd.destroy()

        def _parse_float(s):
            try:
                return float(s)
            except (TypeError, ValueError):
                return None

        def _parse_unit(s):
            v = _parse_float(s)
            if v is None or v < 0.0 or v > 1.0:
                return None
            return v

        def on_save():
            new_table = []
            for v_var, b_var, e_var in row_vars:
                v = _parse_float(v_var.get())
                b = _parse_unit(b_var.get())
                e = _parse_unit(e_var.get())
                if v is None:
                    messagebox.showwarning(
                        "Invalid value",
                        "'Value' cells must be numeric.", parent=top,
                    )
                    return
                if has_range and not (v_min <= v <= v_max):
                    messagebox.showwarning(
                        "Out of range",
                        f"'Value' cells must be within [{v_min:g}, {v_max:g}] "
                        f"for this impact.", parent=top,
                    )
                    return
                if b is None or e is None:
                    messagebox.showwarning(
                        "Invalid value",
                        "'Biomass factor' and 'Energy factor' cells must be numeric values within [0, 1].",
                        parent=top,
                    )
                    return
                new_table.append({"value": v, "biomass_factor": b, "energy_factor": e})
            # Sort by value for predictable interpolation
            new_table.sort(key=lambda r: r["value"])
            self.matrix_tables[key] = new_table
            top.destroy()

        ttk.Button(btns, text="Add Row", command=on_add_row).pack(side="left")
        ttk.Button(btns, text="Remove Last", command=on_remove_last).pack(side="left", padx=5)
        ttk.Button(btns, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(btns, text="Save", command=on_save).pack(side="right", padx=5)

    def add_from_library(self, category="decision_makers"):
        all_lib_fgs = list(self.global_library.get("species_definitions", {}).keys())
        # Filter what's selectable based on category:
        # - Non Decision Makers: only phytoplankton may be added.
        # - Decision Makers: phytoplankton is not selectable.
        if category == "non_decision_makers":
            lib_fgs = [fg for fg in all_lib_fgs if fg == "phytoplankton"]
        else:
            lib_fgs = [fg for fg in all_lib_fgs if fg != "phytoplankton"]
        # Hide groups that are already part of the project (in any category).
        existing_ids = set(self._all_fg_ids())
        lib_fgs = [fg for fg in lib_fgs if fg not in existing_ids]
        if not lib_fgs:
            messagebox.showinfo("Library Empty", "No selectable groups available for this category.")
            return

        top = tk.Toplevel(self.root)
        top.title("Select from Library")
        top.transient(self.root)

        ttk.Label(top, text="Select one or more groups (Ctrl/Shift-click for multi-select):").pack(padx=10, pady=(10, 2), anchor="w")

        list_frame = ttk.Frame(top)
        list_frame.pack(padx=10, pady=5, fill="both", expand=True)

        scrollbar = ttk.Scrollbar(list_frame, orient="vertical")
        lb = tk.Listbox(list_frame, selectmode="extended", height=min(15, max(5, len(lib_fgs))),
                        width=30, exportselection=False, yscrollcommand=scrollbar.set)
        scrollbar.config(command=lb.yview)
        lb.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        lib_fgs.sort(key=lambda fg: self.fg_display(fg).lower())
        for item in lib_fgs:
            lb.insert("end", self.fg_display(item))

        btn_frame = ttk.Frame(top)
        btn_frame.pack(padx=10, pady=(2, 10), fill="x")

        def select_all():
            lb.selection_set(0, "end")

        def do_add():
            selection = lb.curselection()
            if not selection:
                messagebox.showwarning("No Selection", "Please select at least one group.", parent=top)
                return
            added = 0
            for i in selection:
                fg_id = lib_fgs[i]
                if fg_id in self._all_fg_ids():
                    continue
                new_entry = {'group_id': fg_id}
                # Seed initial biomass range from library defaults (supports both
                # the new min/max schema and the legacy scalar `initial_biomass`).
                lib_mn, lib_mx = self._read_initial_biomass_range({}, fg_id)
                if lib_mn is not None and lib_mx is not None:
                    new_entry['initial_biomass_min'] = int(lib_mn)
                    new_entry['initial_biomass_max'] = int(lib_mx)
                self.project_data.setdefault(category, []).append(new_entry)
                self.current_fg_configs[fg_id] = self.global_library["species_definitions"][fg_id]
                # Keep the library's is_decision_maker flag in sync with the
                # category the user chose to add it to.
                lib_entry = self.global_library["species_definitions"].get(fg_id, {})
                desired_dm = (category == "decision_makers")
                if lib_entry.get("is_decision_maker") != desired_dm:
                    lib_entry["is_decision_maker"] = desired_dm
                    self.global_library["species_definitions"][fg_id] = lib_entry
                    self.save_yaml(self.global_library, self.library_path)
                added += 1
            self.update_fg_list()
            self.refresh_matrix()
            if added:
                self._mark_dirty()
            top.destroy()

        ttk.Button(btn_frame, text="Select All", command=select_all).pack(side="left")
        ttk.Button(btn_frame, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(btn_frame, text="Add", command=do_add).pack(side="right", padx=5)
        lb.bind("<Double-Button-1>", lambda e: do_add())

    def add_new_fg(self, category="decision_makers"):
        import tkinter.simpledialog as sd
        fg_id = sd.askstring("New FG", "Enter ID for new Functional Group (English):")
        if fg_id:
            if fg_id in self._all_fg_ids():
                messagebox.showerror("Error", "FG ID already exists in project.")
                return

            is_dm = (category == "decision_makers")
            self.project_data.setdefault(category, []).append(
                {'group_id': fg_id, 'initial_biomass_min': 0, 'initial_biomass_max': 0}
            )
            self.current_fg_configs[fg_id] = {
                "display_name": fg_id,
                "is_decision_maker": is_dm,
                "growth_rate": 0.0,
                "max_energy_reserve": 0.0,
                "resting_metabolism": 0.0,
                "maintenance_level": 0.0,
                "movement_speed": 0.0,
                "movement_cost": 3.0,
                "feeding_cost": 3.0,
            }
            # Add to global library immediately
            if "species_definitions" not in self.global_library:
                self.global_library["species_definitions"] = {}
            self.global_library["species_definitions"][fg_id] = self.current_fg_configs[fg_id]
            self.save_yaml(self.global_library, self.library_path)
            
            self.update_fg_list()
            self.refresh_matrix()
            self._mark_dirty()

    def remove_fg(self, category="decision_makers"):
        listbox = self._listbox_for(category)
        selection = listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        fgs = self.project_data.get(category, [])
        if idx >= len(fgs):
            return
        fg_id = fgs[idx]['group_id']
        self.project_data[category] = [fg for fg in fgs if fg['group_id'] != fg_id]
        self._set_reanchor(fg_id, False)
        self._set_spawn_random(fg_id, False)
        if fg_id in self.current_fg_configs:
            del self.current_fg_configs[fg_id]
        if self.active_fg_category == category:
            self.active_fg_category = None
        self.update_fg_list()
        self.refresh_matrix()
        self._mark_dirty()

    def fg_display(self, fg_id, include_sv=False):
        """Return display label for a functional group with capitalized first letter."""
        cfg = self.current_fg_configs.get(fg_id, {})
        name = cfg.get("display_name") if isinstance(cfg, dict) else None
        if not name:
            name = self.global_library.get("species_definitions", {}).get(fg_id, {}).get("display_name", fg_id)
        if not name:
            name = fg_id
        
        display = name[:1].upper() + name[1:] if name else name
        
        if include_sv:
            sv_name = self.sv_mapping.get(fg_id)
            if sv_name:
                display = f"{display}/{sv_name}"
        return display

    def update_fg_list(self):
        # Sort underlying project lists alphabetically so listbox indices map
        # directly to project_data entries.
        if self.project_data.get('decision_makers'):
            self.project_data['decision_makers'].sort(
                key=lambda fg: self.fg_display(fg['group_id']).lower())
        if self.project_data.get('non_decision_makers'):
            self.project_data['non_decision_makers'].sort(
                key=lambda fg: self.fg_display(fg['group_id']).lower())
        self.fg_listbox.delete(0, "end")
        for fg in self.project_data.get('decision_makers', []) or []:
            self.fg_listbox.insert("end", self.fg_display(fg['group_id']))
        if hasattr(self, 'ndm_listbox'):
            self.ndm_listbox.delete(0, "end")
            for fg in self.project_data.get('non_decision_makers', []) or []:
                self.ndm_listbox.insert("end", self.fg_display(fg['group_id']))
        # Mirror the project FG list into the Inference tab so its inputs
        # always reflect the current set of project FGs.
        if hasattr(self, 'refresh_inference_tab'):
            self.refresh_inference_tab()
        # Apply muted styling and refresh mute-button labels.
        self._apply_listbox_mute_styling()
        self._refresh_mute_button_labels()

    def update_impact_list(self):
        def _impact_display(iv):
            impact_id = iv['impact_id']
            return self.global_library.get("impact_definitions", {}).get(impact_id, {}).get("display_name", impact_id)
        def _impact_display_with_unit(iv):
            base = f"{_impact_display(iv)} ({self._impact_unit(iv['impact_id'])})"
            # Append [observable] marker so the project list makes it obvious
            # which impacts feed into the policy network's input layer.
            if iv.get('observable'):
                base = f"{base} [observable]"
            if iv.get('baseline_map'):
                base = (f"{base} [baseline map muted]" if iv.get('baseline_map_muted')
                        else f"{base} [baseline map]")
            return base
        if self.project_data.get('impact_variables'):
            self.project_data['impact_variables'].sort(key=lambda iv: _impact_display(iv).lower())
        self.impact_listbox.delete(0, "end")
        for iv in self.project_data.get('impact_variables', []):
            self.impact_listbox.insert("end", _impact_display_with_unit(iv))
        self._apply_listbox_mute_styling()
        self._refresh_mute_button_labels()
        if hasattr(self, 'impact_editor_frame'):
            self.on_impact_select()
        if hasattr(self, 'inference_impact_frame'):
            self._refresh_inference_impact_maps()

    def add_impact_from_library(self):
        lib_impacts = list(self.global_library.get("impact_definitions", {}).keys())
        # Hide impacts that are already part of the project.
        existing_ids = {iv['impact_id'] for iv in self.project_data.get('impact_variables', []) or []}
        lib_impacts = [imp for imp in lib_impacts if imp not in existing_ids]
        if not lib_impacts:
            messagebox.showinfo("Library Empty", "No selectable impact variables available.")
            return

        top = tk.Toplevel(self.root)
        top.title("Select Impact Variables from Library")
        top.transient(self.root)

        ttk.Label(top, text="Select one or more impacts (Ctrl/Shift-click for multi-select):").pack(padx=10, pady=(10, 2), anchor="w")

        list_frame = ttk.Frame(top)
        list_frame.pack(padx=10, pady=5, fill="both", expand=True)

        scrollbar = ttk.Scrollbar(list_frame, orient="vertical")
        lb = tk.Listbox(list_frame, selectmode="extended", height=min(15, max(5, len(lib_impacts))),
                        width=30, exportselection=False, yscrollcommand=scrollbar.set)
        scrollbar.config(command=lb.yview)
        lb.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        lib_impacts.sort(key=lambda imp: self.global_library["impact_definitions"][imp].get("display_name", imp).lower())
        for item in lib_impacts:
            display = self.global_library["impact_definitions"][item].get("display_name", item)
            lb.insert("end", display)

        btn_frame = ttk.Frame(top)
        btn_frame.pack(padx=10, pady=(2, 10), fill="x")

        def select_all():
            lb.selection_set(0, "end")

        def do_add():
            selection = lb.curselection()
            if not selection:
                messagebox.showwarning("No Selection", "Please select at least one impact.", parent=top)
                return
            for i in selection:
                impact_id = lib_impacts[i]
                if not any(iv['impact_id'] == impact_id for iv in self.project_data.get('impact_variables', [])):
                    self.project_data.setdefault('impact_variables', []).append({'impact_id': impact_id})
            self.update_impact_list()
            self.refresh_matrix()
            self._mark_dirty()
            top.destroy()

        ttk.Button(btn_frame, text="Select All", command=select_all).pack(side="left")
        ttk.Button(btn_frame, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(btn_frame, text="Add", command=do_add).pack(side="right", padx=5)
        lb.bind("<Double-Button-1>", lambda e: do_add())

    def remove_impact(self):
        selection = self.impact_listbox.curselection()
        if not selection:
            return
        idx = selection[0]
        impact_vars = self.project_data.get('impact_variables', [])
        if idx >= len(impact_vars):
            return
        impact_id = impact_vars[idx]['impact_id']
        self.project_data['impact_variables'] = [iv for iv in impact_vars if iv['impact_id'] != impact_id]
        self.update_impact_list()
        self.refresh_matrix()
        self._mark_dirty()

    def new_project(self):
        self.project_data = {
            "project_metadata": {
                "name": "New Project",
                "reference_grid_width": 60,
                "reference_grid_height": 60,
            },
            "simulation_settings": {},
            "decision_makers": [],
            "non_decision_makers": [],
            "impact_variables": []
        }
        self.current_fg_configs = {}
        self.active_fg_category = None
        self.project_name_var.set("New Project")
        if hasattr(self, 'ref_grid_w_var'):
            self.ref_grid_w_var.set("60")
            self.ref_grid_h_var.set("60")
        self._update_depth_map_view()
        self.update_fg_list()
        self.update_impact_list()
        self.refresh_matrix()
        # Fresh project starts clean (the project_name_var trace fires
        # during set() above and would otherwise mark dirty).
        self._clear_dirty()

    def open_project(self):
        path = filedialog.askopenfilename(filetypes=[("YAML files", "*.yaml")])
        if path:
            self.load_project_from_path(path)

    def load_project_from_path(self, path):
        if not os.path.exists(path):
            messagebox.showerror("Not Found", f"Project file no longer exists:\n{path}")
            self.recent_projects = [p for p in self.recent_projects if p != path]
            self.save_recent_projects()
            self.refresh_recent_menu()
            return
        data = self.load_yaml(path)
        if data:
            self.project_data = data
            self.project_path = path
            self.project_name_var.set(data.get("project_metadata", {}).get("name", "Unnamed Project"))
            # Load reference grid (default 60x60 for legacy projects that
            # predate this field).
            pmeta = data.get("project_metadata", {}) or {}
            # Clamp to MIN_REF (3) — values below the live-validation floor
            # in legacy / hand-edited project files are rounded up so the
            # runtime never sees a sub-3 reference grid.
            _MIN_REF = getattr(self, 'ref_grid_min', 3)
            def _coerce_pos_int(v, default):
                try:
                    iv = int(v)
                except (TypeError, ValueError):
                    return default
                if iv < _MIN_REF:
                    return _MIN_REF
                return iv
            rw = _coerce_pos_int(pmeta.get("reference_grid_width"), 60)
            rh = _coerce_pos_int(pmeta.get("reference_grid_height"), 60)
            if hasattr(self, 'ref_grid_w_var'):
                self.ref_grid_w_var.set(str(rw))
                self.ref_grid_h_var.set(str(rh))
            if hasattr(self, 'daylight_enabled_var'):
                _sim = self.project_data.get("simulation_settings") or {}
                _day = _sim.get("daylight") if isinstance(_sim, dict) else None
                _day = _day if isinstance(_day, dict) else {}
                self.daylight_enabled_var.set(bool(_day.get("enabled", False)))
                _lat = _day.get("latitude_deg")
                try:
                    _lat = "" if _lat is None else f"{float(_lat):g}"
                except (TypeError, ValueError):
                    _lat = ""   # hand-edited garbage: let the user re-enter
                self.daylight_lat_var.set(_lat)
                _start = _day.get("start_day_of_year", "random")
                self.daylight_start_var.set(
                    "random" if _start in (None, "") else str(_start))
                _inf = _day.get("inference_start_day_of_year")
                self.daylight_inference_start_var.set(
                    "" if _inf in (None, "") else str(_inf))
                _kd = _day.get("light_attenuation_per_m")
                self.daylight_kd_var.set("" if _kd is None else str(_kd))
                for _key, _var in (("mixed_layer_depth_m", self.daylight_zmix_var),
                                   ("cloud_transmission", self.daylight_cloud_var)):
                    _vals = _day.get(_key)
                    _var.set(", ".join(f"{v:g}" if isinstance(v, (int, float))
                                       else str(v) for v in _vals)
                             if isinstance(_vals, (list, tuple)) else "")
            if hasattr(self, 'temperature_enabled_var'):
                self._load_temperature_settings()
            if hasattr(self, 'nutrients_enabled_var'):
                self._load_nutrient_settings()
            self._load_spawn_mix_share()
            self._load_depth_observation()
            self._load_temperature_observation()
            self._update_depth_map_view()
            # Tick length. Out-of-range / missing falls back to the
            # historical 6 h, so projects predating the field load
            # Backward compatibility: legacy projects had a single `functional_groups` list.
            # Split it into decision/non-decision based on the library's is_decision_maker flag.
            if 'functional_groups' in self.project_data and (
                'decision_makers' not in self.project_data
                and 'non_decision_makers' not in self.project_data
            ):
                dms, ndms = [], []
                for fg in self.project_data.get('functional_groups', []) or []:
                    gid = fg.get('group_id')
                    if not gid:
                        continue
                    lib_entry = self.global_library.get("species_definitions", {}).get(gid, {})
                    if lib_entry.get('is_decision_maker', False):
                        dms.append({'group_id': gid})
                    else:
                        ndms.append({'group_id': gid})
                self.project_data['decision_makers'] = dms
                self.project_data['non_decision_makers'] = ndms
                self.project_data.pop('functional_groups', None)
            self.project_data.setdefault('decision_makers', [])
            self.project_data.setdefault('non_decision_makers', [])
            self.active_fg_category = None
            # Load configs for active FGs
            self.current_fg_configs = {}
            for gid in self._all_fg_ids():
                if gid in self.global_library.get("species_definitions", {}):
                    self.current_fg_configs[gid] = self.global_library["species_definitions"][gid]
                else:
                    self.current_fg_configs[gid] = {"display_name": gid}
            if 'impact_variables' not in self.project_data:
                self.project_data['impact_variables'] = []
            self.update_fg_list()
            self.update_impact_list()
            self.refresh_matrix()
            self.add_to_recent(path)
            # Loading from disk = clean state. Done after all .set()
            # calls above so the Tk-variable traces don't leave the
            # project marked dirty.
            self._clear_dirty()

    def _on_temperature_layers_modified(self, _event=None):
        """Mark the project dirty when the user edits the layer text."""
        text = self.temperature_layers_text
        if not text.edit_modified():
            return
        text.edit_modified(False)
        self._mark_dirty()

    def _load_temperature_settings(self):
        """Fill the header's Water temperature fields from the project."""
        sim = self.project_data.get("simulation_settings") or {}
        block = sim.get("temperature") if isinstance(sim, dict) else None
        block = block if isinstance(block, dict) else {}
        self.temperature_enabled_var.set(bool(block.get("enabled", False)))
        groups = block.get("group_layers")
        self.temperature_groups_var.set(
            ", ".join(f"{fid}={layer}" for fid, layer in groups.items())
            if isinstance(groups, dict) else "")
        lines = []
        layers = block.get("layers")
        if isinstance(layers, dict):
            for name, values in layers.items():
                if isinstance(values, (list, tuple)):
                    values = ", ".join(f"{v:g}" if isinstance(v, (int, float))
                                       else str(v) for v in values)
                lines.append(f"{name}: {values}")
        text = self.temperature_layers_text
        text.delete("1.0", "end")
        text.insert("1.0", "\n".join(lines))
        text.edit_modified(False)

    def _parse_temperature_fields(self):
        """(layers, group_layers) from the header, or raise ValueError."""
        layers = {}
        raw = self.temperature_layers_text.get("1.0", "end")
        for line in raw.splitlines():
            if not line.strip():
                continue
            name, sep, values = line.partition(":")
            name = name.strip()
            if not sep or not name:
                raise ValueError(f"layer line {line.strip()!r}: write "
                                 "'name: 12 values'")
            try:
                layers[name] = [float(v) for v in
                                values.replace(";", ",").split(",")
                                if v.strip()]
            except ValueError:
                raise ValueError(f"layer '{name}': 12 numbers separated "
                                 "by commas")
        groups = {}
        for item in self.temperature_groups_var.get().replace(";", ",").split(","):
            if not item.strip():
                continue
            fid, sep, layer = item.partition("=")
            if not sep or not fid.strip() or not layer.strip():
                raise ValueError(f"group layer {item.strip()!r}: write "
                                 "'group=layer'")
            groups[fid.strip()] = layer.strip()
        return layers, groups

    def _store_temperature_settings(self):
        """Write the header's Water temperature fields into
        simulation_settings.

        Validated with the loader's own parser (section 143), together
        with the Daylight block it depends on. A project that never had a
        temperature block and leaves the fields empty gets none.
        """
        from lib.world import temperature
        if not hasattr(self, "temperature_enabled_var"):
            return True
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict):
            sim = {}
        enabled = bool(self.temperature_enabled_var.get())
        try:
            layers, groups = self._parse_temperature_fields()
        except ValueError as exc:
            messagebox.showerror("Water temperature", str(exc))
            return False
        if not enabled and not layers and not groups and "temperature" not in sim:
            return True
        block = {"enabled": enabled, "layers": layers, "group_layers": groups}
        if enabled:
            try:
                temperature.parse_settings({"simulation_settings": dict(
                    sim, temperature=block)})
            except ValueError as exc:
                messagebox.showerror("Water temperature", str(exc))
                return False
        if isinstance(sim.get("temperature"), dict):
            # In place, so the comments in the manifest's block survive.
            self._update_mapping(sim["temperature"], block)
        else:
            sim["temperature"] = block
        self.project_data["simulation_settings"] = sim
        return True

    # Section 172: the keys of simulation_settings.nutrients the header
    # edits; (key, monthly-only) - the others take one number or 12.
    NUTRIENT_SERIES = (("surface_umol_l", True), ("sub_mixed_layer_umol_l", True),
                       ("exchange_m_per_day", False))
    SUBSURFACE_SERIES = (("reservoir_umol_l", True),
                         ("reservoir_exchange_m_per_day", False))

    @staticmethod
    def _series_text(value):
        if isinstance(value, (list, tuple)):
            return ", ".join(f"{v:g}" if isinstance(v, (int, float)) else str(v)
                             for v in value)
        return "" if value is None else (f"{value:g}" if isinstance(value, (int, float))
                                         else str(value))

    def _load_nutrient_settings(self):
        """Fill the header's Nutrients fields from the project."""
        sim = self.project_data.get("simulation_settings") or {}
        block = sim.get("nutrients") if isinstance(sim, dict) else None
        block = block if isinstance(block, dict) else {}
        self.nutrients_enabled_var.set(bool(block.get("enabled", False)))
        for key, _monthly in self.NUTRIENT_SERIES:
            self.nutrients_vars[key].set(self._series_text(block.get(key)))
        sub = block.get("subsurface_layer")
        sub = sub if isinstance(sub, dict) else {}
        self.nutrients_sub_enabled_var.set(bool(sub) and bool(sub.get("enabled", True)))
        for key in ("bottom_m", "light_attenuation_per_m"):
            self.nutrients_vars[key].set(self._series_text(sub.get(key)))
        for key, _monthly in self.SUBSURFACE_SERIES:
            self.nutrients_vars[key].set(self._series_text(sub.get(key)))

    @staticmethod
    def _parse_series(text, what, monthly):
        """One number or 12 (``monthly``: exactly 12), or None when empty."""
        text = str(text or "").strip()
        if not text:
            return None
        try:
            values = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            raise ValueError(f"{what}: numbers separated by commas")
        if len(values) == 1 and not monthly:
            return values[0]
        if len(values) != 12:
            raise ValueError(f"{what}: " + ("12 monthly values (Jan..Dec)" if monthly
                                            else "one number or 12 monthly values"))
        return values

    def _nutrient_block(self):
        """(block, keep) from the header's Nutrients fields: the
        simulation_settings.nutrients mapping, and whether to write one at
        all (a project that never had the block and leaves it empty gets
        none). Raises ValueError on a malformed field."""
        sim = self.project_data.get("simulation_settings") or {}
        enabled = bool(self.nutrients_enabled_var.get())
        block = {"enabled": enabled}
        for key, monthly in self.NUTRIENT_SERIES:
            value = self._parse_series(self.nutrients_vars[key].get(), key, monthly)
            if value is not None:
                block[key] = value
        sub = {}
        for key in ("bottom_m", "light_attenuation_per_m"):
            value = self._parse_series(self.nutrients_vars[key].get(),
                                       f"subsurface_layer {key}", False)
            if isinstance(value, list):
                raise ValueError(f"subsurface_layer {key}: one number")
            if value is not None:
                sub[key] = value
        for key, monthly in self.SUBSURFACE_SERIES:
            value = self._parse_series(self.nutrients_vars[key].get(),
                                       f"subsurface_layer {key}", monthly)
            if value is not None:
                sub[key] = value
        sub_on = bool(self.nutrients_sub_enabled_var.get())
        if sub or sub_on:
            if not sub_on:
                sub["enabled"] = False
            block["subsurface_layer"] = sub
        keep = (enabled or len(block) > 1
                or isinstance(sim, dict) and "nutrients" in sim)
        return block, keep

    def _store_nutrient_settings(self):
        """Write the header's Nutrients fields into simulation_settings.

        Validated with the loader's own parser (section 172), together
        with the Daylight block whose light climate it needs.
        """
        from lib.world import nutrients
        if not hasattr(self, "nutrients_enabled_var"):
            return True
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict):
            sim = {}
        try:
            block, keep = self._nutrient_block()
            if block["enabled"]:
                nutrients.parse_settings({"simulation_settings": dict(sim, nutrients=block)})
        except ValueError as exc:
            messagebox.showerror("Nutrients", str(exc))
            return False
        if not keep:
            return True
        if isinstance(sim.get("nutrients"), dict):
            # In place, so the comments in the manifest's block survive.
            self._update_mapping(sim["nutrients"], block)
        else:
            sim["nutrients"] = block
        self.project_data["simulation_settings"] = sim
        return True

    def _store_daylight_settings(self):
        """Write the header's Daylight fields into simulation_settings.

        Validated with the same parser the loader uses, so a project the
        editor saves is one the simulator accepts. Returns False (and
        says why) when the fields cannot be honoured. A project that
        never had a daylight block and leaves it off gets none.
        """
        from lib.world import daylight
        if not hasattr(self, "daylight_enabled_var"):
            return True
        sim = self.project_data.get("simulation_settings")
        if not isinstance(sim, dict):
            sim = {}
        enabled = bool(self.daylight_enabled_var.get())
        lat_str = self.daylight_lat_var.get().strip()
        start_str = self.daylight_start_var.get().strip().lower() or "random"
        if not enabled and not lat_str and "daylight" not in sim:
            return True
        block = dict(sim.get("daylight") or {})
        block["enabled"] = enabled
        if lat_str:
            try:
                block["latitude_deg"] = float(lat_str)
            except ValueError:
                messagebox.showerror("Daylight", "Latitude must be a number.")
                return False
        # Light climate: all three or none (parse_settings checks that).
        kd_str = self.daylight_kd_var.get().strip()
        if kd_str:
            try:
                block["light_attenuation_per_m"] = float(kd_str)
            except ValueError:
                messagebox.showerror("Daylight", "Kd(PAR) must be a number.")
                return False
        else:
            block.pop("light_attenuation_per_m", None)
        for key, var in (("mixed_layer_depth_m", self.daylight_zmix_var),
                         ("cloud_transmission", self.daylight_cloud_var)):
            text = var.get().strip()
            if not text:
                block.pop(key, None)
                continue
            try:
                block[key] = [float(v) for v in text.replace(";", ",").split(",")
                              if v.strip()]
            except ValueError:
                messagebox.showerror(
                    "Daylight", f"{key}: 12 numbers separated by commas.")
                return False
        block["start_day_of_year"] = (
            "random" if start_str == "random" else start_str)
        if start_str != "random":
            try:
                block["start_day_of_year"] = int(start_str)
            except ValueError:
                pass   # rejected by parse_settings below
        inf_str = self.daylight_inference_start_var.get().strip().lower()
        if inf_str in ("", "random"):
            # 'random' would fall back to the Start day: same as empty.
            block.pop("inference_start_day_of_year", None)
        else:
            block["inference_start_day_of_year"] = inf_str
            try:
                block["inference_start_day_of_year"] = int(inf_str)
            except ValueError:
                pass   # rejected by parse_settings below
        try:
            daylight.parse_settings({"simulation_settings": {"daylight": dict(
                block, enabled=True)}} if (enabled or lat_str) else {})
        except ValueError as exc:
            messagebox.showerror("Daylight", str(exc))
            return False
        sim["daylight"] = block
        self.project_data["simulation_settings"] = sim
        return True

    def save_project(self):
        """Persist project_data to YAML. Returns True on success, False if
        the user cancelled the path dialog or the save did not happen."""
        if not self.project_path:
            self.project_path = filedialog.asksaveasfilename(defaultextension=".yaml", filetypes=[("YAML files", "*.yaml")])
        if self.project_path:
            self.project_data["project_metadata"]["name"] = self.project_name_var.get()
            # Persist reference grid. Empty / invalid -> 60. Positive but
            # below MIN_REF (3) -> clamped to MIN_REF so the saved file is
            # always consistent with the live-validation rule.
            _MIN_REF = getattr(self, 'ref_grid_min', 3)
            def _coerce_pos_int(v, default):
                try:
                    iv = int(v)
                except (TypeError, ValueError):
                    return default
                if iv < _MIN_REF:
                    return _MIN_REF
                return iv
            rw = _coerce_pos_int(self.ref_grid_w_var.get(), 60)
            rh = _coerce_pos_int(self.ref_grid_h_var.get(), 60)
            self.project_data["project_metadata"]["reference_grid_width"] = rw
            self.project_data["project_metadata"]["reference_grid_height"] = rh
            # Reflect the clamped value back into the UI so the user sees what
            # was actually saved.
            self.ref_grid_w_var.set(str(rw))
            self.ref_grid_h_var.set(str(rh))
            if not self._store_daylight_settings():
                return False
            if not self._store_temperature_settings():
                return False
            if not self._store_nutrient_settings():
                return False
            if not self._store_spawn_mix_share():
                return False
            if not self._store_depth_observation():
                return False
            if not self._store_temperature_observation():
                return False
            self.save_yaml(self.project_data, self.project_path)
            self.add_to_recent(self.project_path)
            self._clear_dirty()
            messagebox.showinfo("Success", f"Project saved to {self.project_path}")
            return True
        return False

    def load_recent_projects(self):
        if not os.path.exists(self.recent_path):
            return []
        try:
            with open(self.recent_path, 'r', encoding='utf-8') as f:
                lines = [ln.strip() for ln in f.readlines() if ln.strip()]
            return lines[:self.max_recent]
        except Exception:
            return []

    def save_recent_projects(self):
        try:
            with open(self.recent_path, 'w', encoding='utf-8') as f:
                for p in self.recent_projects[:self.max_recent]:
                    f.write(p + "\n")
        except Exception as e:
            print(f"Could not save recent projects: {e}")

    def add_to_recent(self, path):
        if not path:
            return
        path = os.path.abspath(path)
        self.recent_projects = [p for p in self.recent_projects if p != path]
        self.recent_projects.insert(0, path)
        self.recent_projects = self.recent_projects[:self.max_recent]
        self.save_recent_projects()
        self.refresh_recent_menu()

    def refresh_recent_menu(self):
        if not hasattr(self, 'recent_menu'):
            return
        self.recent_menu.delete(0, "end")
        if not self.recent_projects:
            self.recent_menu.add_command(label="(No recent projects)", state="disabled")
            return
        for i, path in enumerate(self.recent_projects, start=1):
            label = f"{i}. {os.path.basename(path)}  \u2014  {path}"
            self.recent_menu.add_command(label=label, command=lambda p=path: self.load_project_from_path(p))
        self.recent_menu.add_separator()
        self.recent_menu.add_command(label="Clear Recent", command=self.clear_recent)

    def clear_recent(self):
        self.recent_projects = []
        self.save_recent_projects()
        self.refresh_recent_menu()

if __name__ == "__main__":
    # Use a DnD-enabled root window when ``tkinterdnd2`` is installed so that
    # the Inference-tab impact-map drop zones accept dragged files. Falls back
    # to a regular ``tk.Tk()`` when the package is missing (drop zones then
    # behave as click-to-browse only).
    root = None
    try:
        from tkinterdnd2 import TkinterDnD
        root = TkinterDnD.Tk()
    except Exception:
        root = None
    if root is None:
        root = tk.Tk()
    app = FGConfigApp(root)
    # Auto-load the most recently used project, if any still exists on disk.
    try:
        for _recent in list(app.recent_projects):
            if os.path.exists(_recent):
                app.load_project_from_path(_recent)
                break
    except Exception as _e:
        print(f"Could not auto-load recent project: {_e}")
    root.mainloop()

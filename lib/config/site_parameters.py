"""Site values: the per-group numbers that belong to the project, not the library.

``fgconfig/fg_library.yaml`` holds static biology, shared by every project.
The numbers below describe a group IN ONE BOX - its density and season
there, where and how fast it is exchanged with the water around it, how
many recruits arrive, which members spawn there - so they live on the
group's entry in the project manifest (``decision_makers`` /
``non_decision_makers``), next to its start biomass (section 375):

- top level: ``outside_density``, ``outside_exchange_rate``,
  ``outside_season``, ``outside_fill``, ``outside_entry``,
  ``outside_entry_depth_table``, ``outside_entry_residents``,
  ``outside_depth_table``, ``outside_depth_season``,
  ``descend_only_bed_depths``, ``spawning``;
- inside ``juvenile_stage``: ``recruit_import``, ``recruit_depth_table``,
  ``adult_import``, ``emigration``, ``outside_exchange`` (the rest of the
  block - graduation, stage growth, stage M1, start share, selectivity -
  stays biology).

``merge_library`` lays a project's site values over the library: a key on
the project entry wins, a key only in the library is kept (an older library
variant that still carries site values keeps working). Every consumer that
reads a library for a project (the loader, the FG editor, the diagnostics)
goes through it, so the engines see exactly what they saw when the values
sat in the library. ``pop_site_values`` and ``store_site_values`` are the
reverse, for the FG editor's Apply: biology to the library, site values to
the project.
"""
import copy

SITE_KEYS = (
    "outside_density",
    "outside_exchange_rate",
    "outside_season",
    "outside_fill",
    "outside_entry",
    "outside_entry_depth_table",
    "outside_entry_residents",
    "outside_depth_table",
    "outside_depth_season",
    "descend_only_bed_depths",
    "spawning",
)
# A group's start pattern on its project entry (``spawn``) has always won
# over the library's (the loader's overrides); since section 375 the merged
# spec carries it too, so every reader sees the pattern the run starts from.
# It is not a site key: the FG editor writes a library pattern back to the
# library and a project pattern back to the project.
START_KEY = "spawn"
STAGE_BLOCK = "juvenile_stage"
SITE_STAGE_KEYS = (
    "recruit_import",
    "recruit_depth_table",
    "adult_import",
    "emigration",
    "outside_exchange",     # section 409: the juveniles' leg of the migration
)
_GROUP_LISTS = ("decision_makers", "non_decision_makers", "functional_groups")


def project_entries(project):
    """``{group_id: entry}`` of every group entry in the manifest, muted too."""
    out = {}
    for key in _GROUP_LISTS:
        for entry in (project or {}).get(key) or []:
            if isinstance(entry, dict) and entry.get("group_id"):
                out.setdefault(entry["group_id"], entry)
    return out


def site_values(entry):
    """The site values on one project group entry: ``{key: value}`` plus,
    when any stage key is set, ``{"juvenile_stage": {key: value}}``."""
    if not isinstance(entry, dict):
        return {}
    out = {k: copy.deepcopy(entry[k]) for k in SITE_KEYS if k in entry}
    block = entry.get(STAGE_BLOCK)
    if isinstance(block, dict):
        stage = {k: copy.deepcopy(block[k]) for k in SITE_STAGE_KEYS if k in block}
        if stage:
            out[STAGE_BLOCK] = stage
    return out


def check_entry(group_id, entry, spec):
    """Refuse a project entry the merge cannot honour: a ``juvenile_stage``
    key other than a site key (stage biology stays in the library), or stage
    site values on a group whose library spec has no juvenile stage."""
    block = entry.get(STAGE_BLOCK) if isinstance(entry, dict) else None
    if block is None:
        return
    if not isinstance(block, dict):
        raise ValueError(f"{group_id}: the project's juvenile_stage must be a mapping")
    other = sorted(set(block) - set(SITE_STAGE_KEYS))
    if other:
        raise ValueError(
            f"{group_id}: juvenile_stage keys {other} are biology and belong in the "
            f"library; the project's juvenile_stage takes only {list(SITE_STAGE_KEYS)}")
    if block and not isinstance((spec or {}).get(STAGE_BLOCK), dict):
        raise ValueError(
            f"{group_id}: the project sets juvenile_stage site values but the library "
            "defines no juvenile_stage for this group")


def start_pattern(entry):
    """The project entry's own start pattern (``spawn``), or None."""
    cfg = entry.get(START_KEY) if isinstance(entry, dict) else None
    return cfg if isinstance(cfg, dict) else None


def merge_species(spec, entry, group_id="?"):
    """One group's library spec with the project entry's site values (and
    its own start pattern) laid over it (a new dict; neither input is
    changed)."""
    site = site_values(entry)
    pattern = start_pattern(entry)
    if not site and pattern is None:
        return spec
    check_entry(group_id, entry, spec)
    out = dict(spec or {})
    if pattern is not None:
        out[START_KEY] = copy.deepcopy(pattern)
    for key, value in site.items():
        if key == STAGE_BLOCK:
            block = dict(out.get(STAGE_BLOCK) or {})
            block.update(value)
            out[STAGE_BLOCK] = block
        else:
            out[key] = value
    return out


def merge_library(library, project):
    """The library a project's run reads: ``species_definitions`` with each
    group's site values from the project laid over it. Returns ``library``
    itself when the project sets none, else a shallow copy (the input is
    never changed)."""
    if not isinstance(library, dict) or not isinstance(project, dict):
        return library
    species = library.get("species_definitions") or {}
    merged = None
    for gid, entry in project_entries(project).items():
        if gid not in species:
            continue
        check_entry(gid, entry, species[gid])
        if not site_values(entry) and start_pattern(entry) is None:
            continue
        if merged is None:
            merged = dict(species)
        merged[gid] = merge_species(species[gid], entry, gid)
    if merged is None:
        return library
    out = dict(library)
    out["species_definitions"] = merged
    return out


def pop_site_values(spec):
    """Take the site values out of a library spec IN PLACE (a ruamel
    mapping keeps the comments of what stays) and return them in the
    project-entry layout of ``site_values``."""
    site = {}
    for key in SITE_KEYS:
        if key in spec:
            site[key] = spec.pop(key)
    block = spec.get(STAGE_BLOCK)
    if isinstance(block, dict):
        stage = {k: block.pop(k) for k in SITE_STAGE_KEYS if k in block}
        if stage:
            site[STAGE_BLOCK] = stage
    return site


def _empty(value):
    return value is None or (isinstance(value, (str, list, tuple, dict)) and len(value) == 0)


def store_site_values(entry, site):
    """Make the site values on a project group entry equal ``site`` (the
    layout of ``site_values``) in place: an empty value removes the key, an
    unchanged one keeps its object (and the comments a ruamel document hangs
    on it); the entry's other keys (start biomass, spawn, muted) are left
    alone."""
    site = site or {}
    for key in SITE_KEYS:
        value = site.get(key)
        if _empty(value):
            entry.pop(key, None)
        elif not (key in entry and entry[key] == value):
            entry[key] = value
    stage = {k: v for k, v in (site.get(STAGE_BLOCK) or {}).items() if not _empty(v)}
    block = entry.get(STAGE_BLOCK)
    if not isinstance(block, dict):
        if stage:
            entry[STAGE_BLOCK] = dict(stage)
        return
    for key in SITE_STAGE_KEYS:
        if key not in stage:
            block.pop(key, None)
        elif not (key in block and block[key] == stage[key]):
            block[key] = stage[key]
    if not block:
        entry.pop(STAGE_BLOCK)


def library_site_keys(library):
    """``{group_id: [keys]}`` of the site values a library still carries
    (the repository library carries none since section 375)."""
    out = {}
    for gid, spec in ((library or {}).get("species_definitions") or {}).items():
        if not isinstance(spec, dict):
            continue
        keys = [k for k in SITE_KEYS if k in spec]
        block = spec.get(STAGE_BLOCK)
        if isinstance(block, dict):
            keys += [f"{STAGE_BLOCK}.{k}" for k in SITE_STAGE_KEYS if k in block]
        if keys:
            out[gid] = keys
    return out

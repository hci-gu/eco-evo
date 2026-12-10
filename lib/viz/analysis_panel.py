"""The inference viewer's ``budget`` and ``analysis`` tabs (section 372).

``budget``: one group at a time (chosen in the list at the right), one bar
per digest period: the inflows stacked above zero and the losses below,
in tonnes per year so a partial period compares with a whole year, a
white mark at the net change per year. A dashed line marks a live change.
The hover box shows the period's tonnes and its realised rates beside the
library's booked P, M1 and M2.

``analysis``: an Analyse button and the analysis text (Markdown) when one
was asked for; the digest's accounting is the model's input, not shown
(section 374.3). The text is written by ``claude -p`` only on a click, in a background thread, so
the window keeps answering; a status line shows the elapsed time.

Section 377, scenarios: a column at the right of the analysis tab keeps
finished rollouts for the session (``+`` adds the rollout whose digest
is written; the list lives in memory and is gone when the viewer closes).
A click marks a row, a click on the marked name renames it (Enter keeps,
Esc drops), the box ticks it for the comparison (at most two: A is the
upper, B the lower); Compare has ``claude -p`` write what differs between
the two outcomes (``rollout_analysis.CompareJob``) in the same text area.

The panel holds no simulation state: the viewer hands it each digest
(``LiveVisualizer.set_digest``) and a restart clears it - not the
scenario list.
"""
import copy
import os
import time

from lib.diagnostics import rollout_analysis
from lib.viz import clipboard
from lib.viz import markdown_render as md

# (flow key in the budget, label, colour); inflows then outflows.
INFLOWS = (
    ("growth", "growth", (90, 180, 110)),
    ("recruit", "recruits", (150, 210, 120)),
    ("adult_import", "adult import", (120, 200, 200)),
    ("other_import", "exchange import", (90, 150, 210)),
    ("layer_in", "layer in", (170, 170, 220)),
)
OUTFLOWS = (
    ("predation", "predation", (210, 90, 80)),
    ("natural", "natural mortality", (150, 150, 160)),
    ("impact", "impacts", (220, 150, 60)),
    ("starvation", "starvation", (170, 110, 200)),
    ("exchange", "emigration/export", (80, 120, 190)),
    ("layer_out", "layer out", (120, 120, 170)),
)
LINE_H = 14
ROW_H = 16
REPEAT_DELAY, REPEAT_EVERY = 0.40, 0.035   # a held key while renaming (s)                    # a scenario row
LIST_MIN_W = 190              # the scenario column's least width


class AnalysisPanel:
    def __init__(self, viz):
        self.viz = viz
        self.digest = None
        self.path = None
        self.group = None
        self.job = None               # the job started last
        self._jobs = {}               # (digest key, language) -> job (374.6)
        self.key = None
        self._wrapped = None          # (cache key, laid-out rows)
        self._fonts = None            # markdown_render.Fonts, made at the first draw
        self._surfaces = {}           # rendered text runs, reused between frames
        self.scroll = 0
        self._group_rects = []
        self._bar_rects = []
        self._button_rect = None
        self._text_rect = None
        self._content_h = 0
        self.rect = None              # the panel's area at the last draw
        # Section 374.8: a text selection (two md positions) and copying.
        self.selection = None
        self._selecting = False
        self._rows = []
        self._shown = None            # the job whose text is on screen
        self._copy_rect = None
        self._copied = None           # (monotonic time, placed?)
        # Section 377: the scenarios (dicts: key, digest, folder, name).
        self.scenarios = []
        self.ticked = []              # keys ticked for the comparison, in tick order
        self.marked = None            # the marked row's key
        self.editing = None           # {"key", "text", "cursor", "anchor", "since"} while renaming
        self.view = None              # None = this rollout; else the compared pair
        self.list_scroll = 0
        self._added = 0               # scenarios added this session (default names)
        self._plus_rect = self._compare_rect = self._remove_rect = None
        self._list_rect = self._edit_rect = None
        self._edit_origin = None      # x of the edited text's first character
        self.held = None              # {"key", "next"}: a held key that repeats
        self._row_rects = []          # (box rect, name rect, key)

    # --- state ------------------------------------------------------------
    def set_digest(self, digest, path=None):
        """A new digest (None clears). A job on an older digest is kept
        running but its text is shown only for the digest it was made from."""
        self.digest = digest
        self.path = path
        # The digest's hash and its accounting text are made once here, not
        # per frame.
        self.key = rollout_analysis.digest_hash(digest) if digest is not None else None
        # A comparison on screen (377) stays as it is, scroll and selection
        # too, while the next rollout runs and hands in its digests.
        if self.view is None:
            self._wrapped = None
            if digest is None:
                self.scroll = 0
        if self.group is None and digest and digest.get("periods"):
            groups = list(digest["periods"][0]["groups"])
            self.group = groups[0] if groups else None

    def _view_key(self):
        """The shown text's job key: the digest's hash, or the compared pair's."""
        if self.view is None:
            return self.key
        return rollout_analysis.compare_key(*self.view["keys"])

    def _language_job(self, lang):
        """The shown view's job in ``lang``: one started here, else a saved
        text found beside the digest (looked up once per language)."""
        vk = self._view_key()
        if vk is None:
            return None
        k = (vk, lang)
        if k not in self._jobs:
            if self.view is not None:
                v = self.view
                self._jobs[k] = rollout_analysis.cached_compare_job(
                    *v["digests"], v["folder"], lang, v["keys"])
            elif self.path is not None:
                self._jobs[k] = rollout_analysis.cached_job(self.digest, self.path, lang, self.key)
        return self._jobs.get(k)

    def _view_digests(self):
        return list(self.view["digests"]) if self.view is not None else [self.digest]

    def _names(self, lang):
        groups = []
        for d in self._view_digests():
            if d is not None:
                groups += rollout_analysis.digest_groups(d)
        return {fid: self.viz._display_name(fid, lang) for fid in dict.fromkeys(groups)}

    def shown_job(self):
        """(job, other_language): the job in the display language, else the
        latest finished one of this view in another language (374.6),
        shown while its translation (374.7, started here at the switch) is
        written."""
        lang = self.viz._lang
        vk = self._view_key()
        job = self._language_job(lang)
        if job is not None and (job.translate is None or job.state == "done"):
            return job, False
        others = [j for (key, _lang), j in self._jobs.items()
                  if key == vk and j is not None and j.state == "done"
                  and j.lang != lang]
        if not others:
            return job, False
        source = max(others, key=lambda j: j.finished or 0.0)
        if job is None:
            # A language switch with a finished text: translate it (one
            # claude -p run, no new analysis); the source is shown meanwhile.
            translate = (source, self._names(source.lang), self._names(lang))
            if self.view is None:
                job = rollout_analysis.AnalysisJob(
                    self.digest, self.path, lang=lang, key=self.key, names=self._names(lang),
                    translate=translate)
            else:
                v = self.view
                job = rollout_analysis.CompareJob(
                    *v["digests"], v["folder"], lang=lang, keys=v["keys"],
                    names=self._names(lang), translate=translate)
            self._jobs[(vk, lang)] = job
        if job.state == "done":
            return job, False
        return source, True

    def translation(self):
        """The display language's translation job, if one is running or failed."""
        job = self._jobs.get((self._view_key(), self.viz._lang))
        return job if job is not None and job.translate is not None else None

    def can_analyse(self):
        if self.digest is None or self.path is None:
            return False
        job = self._jobs.get((self.key, self.viz._lang))
        return not (job is not None and job.state == "running")

    def start(self):
        """Analyse: show this rollout's analysis, writing it if needed."""
        if not self.can_analyse():
            return False
        self.view = None
        # Section 374.4: the text names the groups as the viewer does.
        names = self._names(self.viz._lang)
        self.job = rollout_analysis.AnalysisJob(self.digest, self.path, lang=self.viz._lang,
                                                key=self.key, names=names)
        self._jobs[(self.key, self.viz._lang)] = self.job
        self.scroll = 0
        return True

    # --- scenarios (section 377) --------------------------------------------
    def _scenario(self, key):
        for sc in self.scenarios:
            if sc["key"] == key:
                return sc
        return None

    def can_add(self):
        """The finished rollout (its digest written) is not in the list yet."""
        return (self.digest is not None and self.path is not None
                and self._scenario(self.key) is None)

    def add_scenario(self):
        if not self.can_add():
            return False
        self._added += 1
        name = self.viz._display_name
        summary = rollout_analysis.scenario_summary(self.digest, lambda f: name(f))
        self.scenarios.append({
            "key": self.key, "digest": copy.deepcopy(self.digest),
            "folder": os.path.dirname(os.path.abspath(self.path)),
            "name": f"S{self._added}: {summary}"})
        self.marked = self.key
        return True

    def remove_scenario(self, key):
        sc = self._scenario(key)
        if sc is None:
            return False
        self.scenarios.remove(sc)
        if key in self.ticked:
            self.ticked.remove(key)
        if self.marked == key:
            self.marked = None
        if self.editing is not None and self.editing["key"] == key:
            self._end_edit()
        return True

    def toggle_tick(self, key):
        if key in self.ticked:
            self.ticked.remove(key)
        else:
            self.ticked.append(key)
            if len(self.ticked) > 2:
                self.ticked.pop(0)

    def pair(self):
        """The two ticked scenarios in list order (A upper, B lower), or None."""
        chosen = [sc for sc in self.scenarios if sc["key"] in self.ticked]
        return chosen if len(chosen) == 2 else None

    def can_compare(self):
        return self.pair() is not None

    def compare(self):
        """Compare: show the ticked pair's comparison, writing it if needed."""
        chosen = self.pair()
        if chosen is None:
            return False
        a, b = chosen
        self.view = {"keys": (a["key"], b["key"]), "digests": (a["digest"], b["digest"]),
                     "folder": a["folder"], "names": (a["name"], b["name"])}
        lang = self.viz._lang
        job = self._language_job(lang)
        if job is None or job.state == "error":
            job = rollout_analysis.CompareJob(*self.view["digests"], self.view["folder"],
                                              lang=lang, keys=self.view["keys"],
                                              names=self._names(lang))
            self._jobs[(self._view_key(), lang)] = job
        self.job = job
        self.scroll = 0
        return True

    def pair_names(self):
        """The compared scenarios' names as the list shows them now."""
        if self.view is None:
            return None
        out = []
        for key, fallback in zip(self.view["keys"], self.view["names"]):
            sc = self._scenario(key)
            out.append(sc["name"] if sc is not None else fallback)
        return tuple(out)

    def start_edit(self, key):
        sc = self._scenario(key)
        if sc is None:
            return False
        self.marked = key
        # The whole name starts selected, so the first key typed replaces
        # it; an arrow key ends the selection where the edit is to go on.
        name = sc["name"]
        self.editing = {"key": key, "text": name, "cursor": len(name), "anchor": 0,
                        "since": time.monotonic()}
        self.held = None
        try:
            self.viz._pg.key.start_text_input()
        except Exception:
            pass
        return True

    def _end_edit(self):
        self.editing = None
        self.held = None

    def commit_edit(self):
        if self.editing is None:
            return
        sc = self._scenario(self.editing["key"])
        text = " ".join(self.editing["text"].split())
        if sc is not None and text:
            sc["name"] = text
        self._end_edit()

    @staticmethod
    def _span(ed):
        """The selected characters (start, end); empty when start == end."""
        a, b = ed["anchor"], ed["cursor"]
        return (min(a, b), max(a, b)) if a is not None else (b, b)

    def _replace(self, ed, start, end, typed=""):
        ed["text"] = ed["text"][:start] + typed + ed["text"][end:]
        ed["cursor"], ed["anchor"] = start + len(typed), None

    def _repeating(self):
        pg = self.viz._pg
        return (pg.K_BACKSPACE, pg.K_DELETE, pg.K_LEFT, pg.K_RIGHT)

    def _edit_key(self, event):
        key = event.key
        self.held = None
        if key in self._repeating():
            self.held = {"key": key, "next": time.monotonic() + REPEAT_DELAY}
        self._apply_key(key)

    def repeat_due(self):
        """Seconds until a held key repeats, or None."""
        if self.held is None or self.editing is None:
            return None
        return max(0.0, self.held["next"] - time.monotonic())

    def poll_held(self):
        """Repeat a held Backspace, Delete or arrow. The viewer has no key
        repeat (pygame's own does not fire here), so the field repeats a key
        itself until its KEYUP, or until the keyboard state says it is up
        (a KEYUP lost to a focus change). Called by every redraw."""
        held = self.held
        if held is None or self.editing is None:
            self.held = None
            return
        now = time.monotonic()
        if now < held["next"]:
            return
        try:
            down = self.viz._pg.key.get_pressed()[held["key"]]
        except Exception:
            down = False
        if not down:
            self.held = None
            return
        times = min(10, 1 + int((now - held["next"]) / REPEAT_EVERY))
        held["next"] += times * REPEAT_EVERY
        for _ in range(times):
            self._apply_key(held["key"])

    def _apply_key(self, key):
        pg = self.viz._pg
        ed = self.editing
        if ed is None:
            return
        text, cur = ed["text"], ed["cursor"]
        start, end = self._span(ed)
        ed["since"] = time.monotonic()
        if key in (pg.K_RETURN, pg.K_KP_ENTER):
            self.commit_edit()
        elif key == pg.K_ESCAPE:
            self._end_edit()
        elif key in (pg.K_BACKSPACE, pg.K_DELETE) and start < end:
            self._replace(ed, start, end)
        elif key == pg.K_BACKSPACE and cur > 0:
            self._replace(ed, cur - 1, cur)
        elif key == pg.K_DELETE and cur < len(text):
            self._replace(ed, cur, cur + 1)
        elif key == pg.K_LEFT:
            ed["cursor"], ed["anchor"] = (start if start < end else max(0, cur - 1)), None
        elif key == pg.K_RIGHT:
            ed["cursor"], ed["anchor"] = (end if start < end else min(len(text), cur + 1)), None
        elif key == pg.K_HOME:
            ed["cursor"], ed["anchor"] = 0, None
        elif key == pg.K_END:
            ed["cursor"], ed["anchor"] = len(text), None

    def _edit_text(self, typed):
        ed = self.editing
        typed = "".join(ch for ch in typed if ch.isprintable())
        if not typed:
            return
        self._replace(ed, *self._span(ed), typed)
        ed["since"] = time.monotonic()

    def _edit_click(self, mx):
        """A click in the field puts the cursor at the nearest character
        and ends the selection."""
        ed, font = self.editing, self.viz._font
        x0 = self._edit_origin
        if x0 is None:
            return
        text = ed["text"]
        best = min(range(len(text) + 1),
                   key=lambda i: abs(x0 + font.size(text[:i])[0] - mx))
        ed["cursor"], ed["anchor"], ed["since"] = best, None, time.monotonic()

    # --- events -----------------------------------------------------------
    def click(self, tab, pos):
        mx, my = pos
        if tab == "budget":
            for rect, fid in self._group_rects:
                if _hit(rect, mx, my):
                    self.group = fid
                    return True
        elif tab == "analysis":
            if self._button_rect is not None and _hit(self._button_rect, mx, my):
                self.start()
                return True
            if self._copy_rect is not None and _hit(self._copy_rect, mx, my):
                self.copy()
                return True
            if self._plus_rect is not None and _hit(self._plus_rect, mx, my):
                self.add_scenario()
                return True
            if self._compare_rect is not None and _hit(self._compare_rect, mx, my):
                self.compare()
                return True
            if self._remove_rect is not None and _hit(self._remove_rect, mx, my):
                self.remove_scenario(self.marked)
                return True
            for box, name_rect, key in self._row_rects:
                if _hit(box, mx, my):
                    self.toggle_tick(key)
                    return True
                if _hit(name_rect, mx, my):
                    # A click on the marked name renames it (377).
                    if self.marked == key and self.editing is None:
                        self.start_edit(key)
                    else:
                        self.marked = key
                    return True
        return False

    # --- selection and copying (section 374.8) ------------------------------
    def _position(self, pos):
        x, top, _w, view = self._text_rect
        py = min(max(pos[1], top), top + view - 1) - top + self.scroll
        return md.hit(self._rows, self._fonts, pos[0] - (x + 12), py)

    def has_selection(self):
        return self.selection is not None and self.selection[0] != self.selection[1]

    def copy(self):
        """The selection as plain text, or without one the whole analysis
        (its Markdown), on the clipboard."""
        if self.has_selection():
            text = md.selected_text(self._rows, *self.selection)
        elif self._shown is not None:
            text = self._shown.text
        else:
            return False
        self._copied = (time.monotonic(), clipboard.copy(text))
        return self._copied[1]

    def handle_event(self, event, tab):
        """Drag to select, Ctrl+C to copy, Ctrl+A to select all in the
        analysis text. True when the event was the panel's."""
        pg = self.viz._pg
        kind = event.type
        # Section 377: renaming a scenario takes every key (TAB, Esc, the
        # viewer's hotkeys) until Enter, Esc or a click outside the field.
        if self.editing is not None:
            if kind == getattr(pg, "TEXTINPUT", None):
                self._edit_text(event.text)
                return True
            if kind == pg.KEYDOWN:
                self._edit_key(event)
                return True
            if kind == pg.KEYUP:
                if self.held is not None and self.held["key"] == event.key:
                    self.held = None
                return True
            if kind == pg.MOUSEBUTTONDOWN and getattr(event, "button", 0) == 1:
                if self._edit_rect is not None and _hit(self._edit_rect, *event.pos):
                    self._edit_click(event.pos[0])
                    return True
                self.commit_edit()
        if (tab == "analysis" and kind == pg.KEYDOWN and self.marked is not None
                and not getattr(event, "mod", 0) & pg.KMOD_CTRL):
            if event.key == pg.K_DELETE:
                self.remove_scenario(self.marked)
                return True
            if event.key == pg.K_F2:
                self.start_edit(self.marked)
                return True
        if tab != "analysis" or self._text_rect is None or not self._rows:
            self._selecting = False
            return False
        if kind == pg.MOUSEBUTTONDOWN and getattr(event, "button", 0) == 1 \
                and _hit(self._text_rect, *event.pos):
            here = self._position(event.pos)
            self.selection = (here, here)
            self._selecting = True
            return True
        if kind == pg.MOUSEMOTION and self._selecting:
            x, top, _w, view = self._text_rect
            # Past the text's top or bottom edge the text scrolls along.
            if event.pos[1] < top:
                self.scroll = max(0, self.scroll - LINE_H)
            elif event.pos[1] >= top + view:
                self.scroll = min(max(0, self._content_h - view), self.scroll + LINE_H)
            self.selection = (self.selection[0], self._position(event.pos))
            return True
        if kind == pg.MOUSEBUTTONUP and getattr(event, "button", 0) == 1 and self._selecting:
            self._selecting = False
            return True
        if kind == pg.KEYDOWN and getattr(event, "mod", 0) & pg.KMOD_CTRL:
            if event.key == pg.K_c:
                self.copy()
                return True
            if event.key == pg.K_a:
                self.selection = md.all_positions(self._rows)
                return True
        return False

    def wheel(self, tab, pos, dy):
        if tab != "analysis" or dy == 0:
            return False
        if self._list_rect is not None and _hit(self._list_rect, *pos):
            rows = self._list_rect[3] // ROW_H
            top = max(0, len(self.scenarios) - rows)
            self.list_scroll = max(0, min(top, self.list_scroll - dy))
            return True
        if self._text_rect is None:
            return False
        if not _hit(self._text_rect, *pos):
            return False
        view = self._text_rect[3]
        self.scroll = max(0, min(max(0, self._content_h - view), self.scroll - dy * 3 * LINE_H))
        return True

    # --- drawing ----------------------------------------------------------
    def draw(self, tab, rect):
        """Draw ``tab`` inside ``rect`` (x, y, w, h), below the tab strip
        and title the viewer has drawn."""
        self.rect = tuple(int(v) for v in rect)
        if tab == "budget":
            self._draw_budget(rect)
        else:
            self._draw_analysis(rect)

    def _text(self, text, pos, col=(200, 200, 210), font=None):
        surf = (font or self.viz._font).render(text, True, col)
        self.viz._screen.blit(surf, pos)
        return surf.get_width()

    def _empty(self, rect, message):
        x, y, w, h = rect
        self._text(self.viz._t(message), (x + 10, y + 10), (150, 150, 160))

    def _draw_budget(self, rect):
        viz, pg = self.viz, self.viz._pg
        self._group_rects, self._bar_rects = [], []
        x, y, w, h = rect
        if not self.digest or not self.digest.get("periods"):
            self._empty(rect, "The budget appears at the first year's end (or the rollout's end).")
            return
        periods = self.digest["periods"]
        groups = list(periods[0]["groups"])
        if self.group not in groups:
            self.group = groups[0]
        # The group list at the right (the legend's place).
        list_w = getattr(viz, "_legend_w", 140)
        lx = x + w - list_w + 4
        for i, fid in enumerate(groups):
            ry = y + 4 + i * LINE_H
            sel = fid == self.group
            r = (lx - 2, ry - 1, list_w - 6, LINE_H)
            if sel:
                pg.draw.rect(viz._screen, (45, 45, 60), r)
            self._text(viz._display_name(fid), (lx, ry), (240, 240, 250) if sel else (150, 150, 160))
            self._group_rects.append((r, fid))
        # The bars.
        px0, py0 = x + 56, y + 8
        pw, ph = w - list_w - 66, h - 30
        if pw < 40 or ph < 40:
            return
        rows = []
        for p in periods:
            b = p["groups"][self.group]["budget"]
            years = max(p["years"], 1e-12)
            up = [(k, b.get(k, 0.0) / years) for k, _l, _c in INFLOWS]
            down = [(k, b.get(k, 0.0) / years) for k, _l, _c in OUTFLOWS]
            rows.append((p, up, down, (b["b_end"] - b["b_start"]) / years))
        top = max([sum(v for _k, v in up) for _p, up, _d, _n in rows] + [1e-12])
        bottom = max([sum(v for _k, v in down) for _p, _u, down, _n in rows] + [1e-12])
        span = top + bottom
        zero_y = py0 + ph * top / span
        scale = ph / span
        # Axis, zero line and three labels.
        pg.draw.line(viz._screen, (90, 90, 100), (px0, py0), (px0, py0 + ph))
        pg.draw.line(viz._screen, (120, 120, 130), (px0, zero_y), (px0 + pw, zero_y))
        for value in (top, 0.0, -bottom):
            vy = zero_y - value * scale
            self._text(_short(value), (x + 4, vy - 6), (150, 150, 160))
        self._text(viz._t("t/yr"), (x + 4, py0 + ph + 4), (150, 150, 160))
        n = len(rows)
        slot = pw / max(n, 1)
        bw = max(4, min(48, int(slot * 0.6)))
        colours = {k: c for k, _l, c in INFLOWS + OUTFLOWS}
        prev_regime = None
        for i, (p, up, down, net) in enumerate(rows):
            cx = px0 + slot * (i + 0.5)
            bx = int(cx - bw / 2)
            if prev_regime is not None and p["regime"] != prev_regime:
                lx0 = int(px0 + slot * i)
                for yy in range(int(py0), int(py0 + ph), 6):
                    pg.draw.line(viz._screen, (200, 200, 120), (lx0, yy), (lx0, yy + 3))
            prev_regime = p["regime"]
            acc = zero_y
            for k, v in up:
                if v <= 0:
                    continue
                hgt = v * scale
                pg.draw.rect(viz._screen, colours[k], (bx, int(acc - hgt), bw, max(1, int(round(hgt)))))
                acc -= hgt
            acc = zero_y
            for k, v in down:
                if v <= 0:
                    continue
                hgt = v * scale
                pg.draw.rect(viz._screen, colours[k], (bx, int(acc), bw, max(1, int(round(hgt)))))
                acc += hgt
            ny = int(zero_y - net * scale)
            pg.draw.line(viz._screen, (250, 250, 250), (bx - 3, ny), (bx + bw + 2, ny), 2)
            label = viz._t("y{n}", n=p["year"]) + ("" if p.get("whole_year") else "*")
            self._text(label, (int(cx) - 8, py0 + ph + 4), (170, 170, 180))
            self._bar_rects.append(((int(px0 + slot * i), py0, int(slot), ph), p))
        # Key under the group list: the flows this group has.
        present = [(label, col) for k, label, col in INFLOWS + OUTFLOWS
                   if any(abs(p["groups"][self.group]["budget"].get(k, 0.0)) > 0 for p in periods)]
        ky = y + 4 + (len(groups) + 1) * LINE_H
        for label, col in present:
            if ky + LINE_H > y + h:
                break
            pg.draw.rect(viz._screen, col, (lx, ky + 3, 8, 8))
            self._text(viz._t(label), (lx + 12, ky), (160, 160, 170))
            ky += LINE_H
        self._draw_budget_hover(rect)

    def _draw_budget_hover(self, rect):
        viz, pg = self.viz, self.viz._pg
        try:
            mx, my = pg.mouse.get_pos()
        except Exception:
            return
        for r, p in self._bar_rects:
            if not _hit(r, mx, my):
                continue
            g = p["groups"][self.group]
            b, rates = g["budget"], g["rates"]
            years = max(p["years"], 1e-12)
            booked = (self.digest.get("booked") or {}).get(self.group) or {}
            lines = [(f"{viz._display_name(self.group)}, " + viz._t("year {n}", n=p["year"])
                      + ("" if p.get("whole_year") else f" ({p['years']:.2f} yr)"),
                      (240, 240, 250)),
                     (f"B {b['b_start']:.4g} -> {b['b_end']:.4g} t, mean {b['b_mean']:.4g} t",
                      (200, 200, 210)), None]
            for k, label, col in INFLOWS + OUTFLOWS:
                t = b.get(k, 0.0)
                if abs(t) <= 1e-6 * max(b["b_mean"], 1e-12):
                    continue
                rate = t / (b["b_mean"] * years) if b["b_mean"] > 0 else 0.0
                lines.append((f"{viz._t(label)}: {t:.4g} t  ({rate:.3f} /yr)", col))
            if b["b_mean"] > 0 and abs(b["residual"]) > rollout_analysis.RESIDUAL_TOL * b["b_mean"]:
                lines.append((f"residual {b['residual']:.3g} t", (240, 120, 100)))
            lines.append(None)
            if "P" in booked and rates.get("growth") is not None:
                lines.append((f"P {rates['growth']:.3f} /yr (booked {booked['P']:.3f})", (200, 200, 210)))
            if "M1" in booked and rates.get("natural") is not None:
                lines.append((f"M1 {rates['natural']:.3f} /yr (booked {booked['M1']:.3f})",
                              (200, 200, 210)))
            m2 = g.get("m2_by_predator") or {}
            for pred in sorted(set(m2) | set(booked.get("M2") or {})):
                real = m2.get(pred)
                bk = (booked.get("M2") or {}).get(pred)
                lines.append((f"M2 {viz._display_name(pred)} "
                              f"{'-' if real is None else f'{real:.3f}'} /yr"
                              f" (booked {'-' if bk is None else f'{bk:.3f}'})", (200, 200, 210)))
            if g.get("fill") is not None:
                lines.append((f"fill {g['fill']:.2f}", (200, 200, 210)))
            viz._draw_tooltip_box(lines, mx, my, flip_rect=rect, clamp_rect=rect)
            return

    def _button(self, rect, label, enabled):
        viz, pg = self.viz, self.viz._pg
        pg.draw.rect(viz._screen, (55, 55, 75) if enabled else (35, 35, 42), rect)
        pg.draw.rect(viz._screen, (110, 110, 130), rect, 1)
        tw = viz._font.size(label)[0]
        self._text(label, (rect[0] + (rect[2] - tw) // 2, rect[1] + 3),
                   (235, 235, 245) if enabled else (110, 110, 120))

    def _status(self, job, other, matches, running):
        viz = self.viz
        if self.view is not None:
            a, b = self.pair_names()
            if running:
                return viz._t("Comparing A and B with claude -p ... {s} s", s=int(job.elapsed()))
            if matches and job.state == "error":
                return viz._t("The comparison failed: {error}", error=job.error[:160])
            if matches and job.state == "done" and job.cached:
                return viz._t("Comparison (saved earlier for these two scenarios)")
            if matches and job.state == "done" and job.translate is not None:
                return viz._t("Comparison translated from {language} in {s} s (claude -p)",
                              language=language_name(viz._lang, job.source_lang),
                              s=int(job.elapsed()))
            if matches and job.state == "done":
                return viz._t("Comparison written in {s} s (claude -p)", s=int(job.elapsed()))
            if other and self.translation() is not None and self.translation().state == "running":
                return viz._t("Translating the comparison from {language} with claude -p ... {s} s",
                              language=language_name(viz._lang, job.lang),
                              s=int(self.translation().elapsed()))
            if other and self.translation() is not None:
                return viz._t("The translation failed: {error}", error=self.translation().error[:160])
            return viz._t("Comparing A and B with claude -p ... {s} s", s=0)
        if self.digest is None:
            return viz._t("No digest yet: it is written when the rollout reaches its length.")
        if self.path is None:
            return viz._t("The rollout is running: the analysis opens at its end.")
        if running:
            return viz._t("Writing the analysis with claude -p ... {s} s", s=int(job.elapsed()))
        if matches and job.state == "error":
            return viz._t("The analysis failed: {error}", error=job.error[:160])
        if matches and job.state == "done" and job.cached:
            return viz._t("Analysis (saved earlier for this rollout)")
        if matches and job.state == "done" and job.translate is not None:
            return viz._t("Analysis translated from {language} in {s} s (claude -p)",
                          language=language_name(viz._lang, job.source_lang), s=int(job.elapsed()))
        if matches and job.state == "done":
            return viz._t("Analysis written in {s} s (claude -p)", s=int(job.elapsed()))
        if other and self.translation() is not None and self.translation().state == "running":
            return viz._t("Translating the analysis from {language} with claude -p ... {s} s",
                          language=language_name(viz._lang, job.lang),
                          s=int(self.translation().elapsed()))
        if other and self.translation() is not None:
            return viz._t("The translation failed: {error}", error=self.translation().error[:160])
        return viz._t("Click Analyse to have claude -p write an analysis of this rollout.")

    def _draw_analysis(self, rect):
        viz, pg = self.viz, self.viz._pg
        x, y, w, h = rect
        # Section 377: the scenario column at the right; the text at the left.
        list_w = min(max(getattr(viz, "_legend_w", 140), LIST_MIN_W), max(w // 3, 60))
        tw_ = w - list_w - 6
        # The button and the status line.
        job, other = self.shown_job()
        matches = job is not None and not other
        running = matches and job.state == "running"
        enabled = self.can_analyse()
        bw = viz._t_width(viz._font, "Analyse") + 16
        self._button_rect = (x + 8, y + 4, bw, 18)
        self._button(self._button_rect, viz._t("Analyse"), enabled)
        # The copy button: the selection, or the whole text (374.8).
        can_copy = self._rows and self._shown is not None
        cw = viz._t_width(viz._font, "Copy") + 16
        self._copy_rect = (x + bw + 14, y + 4, cw, 18) if can_copy else None
        self._button((x + bw + 14, y + 4, cw, 18), viz._t("Copy"), bool(can_copy))
        bw += cw + 6
        status = self._status(job, other, matches, running)
        if self._copied is not None and time.monotonic() - self._copied[0] < 2.5:
            status = viz._t("Copied to the clipboard.") if self._copied[1] \
                else viz._t("Copying failed: no clipboard.")
        viz._screen.set_clip(pg.Rect(x, y, tw_, h))
        self._text(status, (x + bw + 18, y + 7), (170, 170, 180))
        # A comparison names its scenarios above the text.
        top = y + 28
        if self.view is not None:
            a, b = self.pair_names()
            self._text(f"A: {a}", (x + 12, top), (150, 200, 240))
            self._text(f"B: {b}", (x + 12, top + LINE_H), (240, 190, 130))
            top += 2 * LINE_H + 4
        viz._screen.set_clip(None)
        # The scrolled text: the analysis or the comparison (when asked for).
        view = y + h - top
        self._text_rect = (x, top, tw_, view)
        shown = job if job is not None and job.state == "done" else None
        cache_key = (self._view_key(), tw_, id(shown))
        if self._fonts is None:
            self._fonts = md.Fonts(pg)
        if self._wrapped is None or self._wrapped[0] != cache_key:
            self._wrapped = (cache_key, self._layout(shown, tw_ - 28))
            self.selection, self._selecting = None, False
        rows = self._wrapped[1]
        self._rows, self._shown = rows, shown
        self._content_h = md.height(rows)
        self.scroll = max(0, min(self.scroll, max(0, self._content_h - view)))
        viz._screen.set_clip(pg.Rect(x, top, tw_, view))
        md.draw(viz._screen, self._fonts, rows, x + 12, top, self.scroll, view,
                cache=self._surfaces, selection=self.selection)
        viz._screen.set_clip(None)
        self._draw_scenarios((x + w - list_w, y, list_w, h))

    def _draw_scenarios(self, rect):
        """The scenario column (377): a fixed header (title, +, Compare) so
        the buttons stay put however long the list grows, then the rows."""
        viz, pg = self.viz, self.viz._pg
        x, y, w, h = rect
        pg.draw.line(viz._screen, (60, 60, 70), (x - 3, y), (x - 3, y + h))
        self._text(viz._t("Scenarios"), (x + 4, y + 7), (200, 200, 210))
        self._plus_rect = (x + w - 26, y + 4, 20, 18)
        self._button(self._plus_rect, "+", self.can_add())
        self._compare_rect = (x + 4, y + 26, w - 10, 18)
        self._button(self._compare_rect, viz._t("Compare"), self.can_compare())
        top = y + 50
        self._list_rect = (x, top, w, max(0, y + h - top))
        self._row_rects, self._remove_rect, self._edit_rect = [], None, None
        if not self.scenarios:
            for i, line in enumerate(_wrap(viz._font, viz._t(
                    "+ adds the finished rollout. Tick two to compare them."), w - 10)):
                self._text(line, (x + 4, top + i * LINE_H), (150, 150, 160))
            self._draw_scenario_hover(rect)
            return
        rows = max(1, self._list_rect[3] // ROW_H)
        self.list_scroll = max(0, min(self.list_scroll, max(0, len(self.scenarios) - rows)))
        letters = {}
        chosen = [sc["key"] for sc in self.scenarios if sc["key"] in self.ticked]
        if len(chosen) == 2:
            letters = {chosen[0]: "A", chosen[1]: "B"}
        viz._screen.set_clip(pg.Rect(*self._list_rect))
        for i, sc in enumerate(self.scenarios[self.list_scroll:self.list_scroll + rows]):
            ry = top + i * ROW_H
            key = sc["key"]
            marked = key == self.marked
            if marked:
                pg.draw.rect(viz._screen, (45, 45, 60), (x, ry, w - 2, ROW_H))
            box = (x + 4, ry + 2, 12, 12)
            ticked = key in self.ticked
            pg.draw.rect(viz._screen, (70, 90, 130) if ticked else (30, 30, 36), box)
            pg.draw.rect(viz._screen, (130, 130, 150), box, 1)
            if ticked:
                self._text(letters.get(key, "x"), (box[0] + 2, box[1] - 1), (240, 240, 250))
            name_x = x + 22
            name_w = w - 26 - (16 if marked and self.editing is None else 0)
            name_rect = (name_x - 2, ry, name_w + 2, ROW_H)
            self._row_rects.append(((x, ry, 20, ROW_H), name_rect, key))
            if self.editing is not None and self.editing["key"] == key:
                self._edit_rect = name_rect
                pg.draw.rect(viz._screen, (20, 20, 26), name_rect)
                pg.draw.rect(viz._screen, (150, 150, 190), name_rect, 1)
                ed = self.editing
                text, cur = ed["text"], ed["cursor"]
                # The field scrolls so the cursor stays in view.
                cx = viz._font.size(text[:cur])[0]
                shift = max(0, cx - (name_w - 8))
                self._edit_origin = name_x - shift
                viz._screen.set_clip(pg.Rect(*name_rect).clip(pg.Rect(*self._list_rect)))
                start, end = self._span(ed)
                if start < end:
                    sx = viz._font.size(text[:start])[0]
                    ex = viz._font.size(text[:end])[0]
                    pg.draw.rect(viz._screen, (60, 90, 150),
                                 (name_x - shift + sx, ry + 2, ex - sx, ROW_H - 4))
                self._text(text, (name_x - shift, ry + 1), (245, 245, 250))
                # The cursor blinks, but stays lit for a moment after a key.
                if int((time.monotonic() - ed["since"]) * 2) % 2 == 0:
                    pg.draw.line(viz._screen, (245, 245, 250),
                                 (name_x - shift + cx, ry + 2), (name_x - shift + cx, ry + ROW_H - 3))
                viz._screen.set_clip(pg.Rect(*self._list_rect))
                continue
            label = _fit(viz._font, sc["name"], name_w)
            self._text(label, (name_x, ry + 1), (240, 240, 250) if marked else (180, 180, 190))
            if marked:
                self._remove_rect = (x + w - 18, ry + 1, 14, ROW_H - 2)
                self._text("x", (x + w - 14, ry), (200, 140, 130))
        viz._screen.set_clip(None)
        self._draw_scenario_hover(rect)

    def _draw_scenario_hover(self, rect):
        viz, pg = self.viz, self.viz._pg
        try:
            mx, my = pg.mouse.get_pos()
        except Exception:
            return
        panel = self.rect or rect
        lines = None
        if self._plus_rect is not None and _hit(self._plus_rect, mx, my):
            if self.can_add():
                text = "Add this rollout to the scenarios."
            elif self.digest is not None and self.path is not None:
                text = "This rollout is in the list."
            else:
                text = "Available when the rollout has finished."
            lines = [(viz._t(text), (220, 220, 230))]
        elif self._compare_rect is not None and _hit(self._compare_rect, mx, my) \
                and not self.can_compare():
            lines = [(viz._t("Tick two scenarios to compare them."), (220, 220, 230))]
        elif self._remove_rect is not None and _hit(self._remove_rect, mx, my):
            lines = [(viz._t("Remove from the list (Del)."), (220, 220, 230))]
        elif self.editing is None:
            for box, name_rect, key in self._row_rects:
                if not (_hit(box, mx, my) or _hit(name_rect, mx, my)):
                    continue
                sc = self._scenario(key)
                lines = [(sc["name"], (240, 240, 250)), None]
                lines += [(t, (200, 200, 210))
                          for t in rollout_analysis.scenario_lines(sc["digest"])]
                lines += [None, (viz._t("Click the marked name to rename it (F2)."),
                                 (160, 160, 170))]
                break
        if lines:
            viz._draw_tooltip_box(lines, mx, my, flip_rect=panel, clamp_rect=panel)

    def _layout(self, job, width):
        """Rows of the shown analysis (Markdown): built when the digest,
        width or shown job changes, never per frame."""
        if job is None:
            return []
        return md.layout(md.parse(job.text), self._fonts, width)


# Language names in each display language (the fallback's status line).
LANGUAGE_NAMES = {
    "en": {"en": "English", "sv": "Swedish", "it": "Italian"},
    "sv": {"en": "engelska", "sv": "svenska", "it": "italienska"},
    "it": {"en": "inglese", "sv": "svedese", "it": "italiano"},
}


def language_name(display, lang):
    return LANGUAGE_NAMES.get(display, LANGUAGE_NAMES["en"]).get(lang, lang)


def _fit(font, text, width):
    """``text`` cut with an ellipsis to ``width`` pixels."""
    if font.size(text)[0] <= width:
        return text
    while text and font.size(text + "...")[0] > width:
        text = text[:-1]
    return text + "..."


def _wrap(font, text, width):
    """``text`` in lines of at most ``width`` pixels, broken at spaces."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and font.size(trial)[0] > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + ([line] if line else [])


def _hit(rect, mx, my):
    rx, ry, rw, rh = rect
    return rx <= mx < rx + rw and ry <= my < ry + rh


def _short(value):
    a = abs(value)
    if a >= 1e6:
        return f"{value / 1e6:.1f}M"
    if a >= 1e3:
        return f"{value / 1e3:.1f}k"
    if a >= 10:
        return f"{value:.0f}"
    return f"{value:.2g}"

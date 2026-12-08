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

The panel holds no simulation state: the viewer hands it each digest
(``LiveVisualizer.set_digest``) and a restart clears it.
"""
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

    # --- state ------------------------------------------------------------
    def set_digest(self, digest, path=None):
        """A new digest (None clears). A job on an older digest is kept
        running but its text is shown only for the digest it was made from."""
        self.digest = digest
        self.path = path
        # The digest's hash and its accounting text are made once here, not
        # per frame.
        self.key = rollout_analysis.digest_hash(digest) if digest is not None else None
        self._wrapped = None
        if digest is None:
            self.scroll = 0
        if self.group is None and digest and digest.get("periods"):
            groups = list(digest["periods"][0]["groups"])
            self.group = groups[0] if groups else None

    def _language_job(self, lang):
        """This digest's job in ``lang``: one started here, else a saved
        text found beside the digest (looked up once per language)."""
        if self.digest is None:
            return None
        k = (self.key, lang)
        if k not in self._jobs and self.path is not None:
            self._jobs[k] = rollout_analysis.cached_job(self.digest, self.path, lang, self.key)
        return self._jobs.get(k)

    def _names(self, lang):
        return {fid: self.viz._display_name(fid, lang)
                for fid in rollout_analysis.digest_groups(self.digest)}

    def shown_job(self):
        """(job, other_language): the job in the display language, else the
        latest finished one of this digest in another language (374.6),
        shown while its translation (374.7, started here at the switch) is
        written."""
        lang = self.viz._lang
        job = self._language_job(lang)
        if job is not None and (job.translate is None or job.state == "done"):
            return job, False
        others = [j for (key, _lang), j in self._jobs.items()
                  if key == self.key and j is not None and j.state == "done"
                  and j.lang != lang]
        if not others:
            return job, False
        source = max(others, key=lambda j: j.finished or 0.0)
        if job is None:
            # A language switch with a finished text: translate it (one
            # claude -p run, no new analysis); the source is shown meanwhile.
            job = rollout_analysis.AnalysisJob(
                self.digest, self.path, lang=lang, key=self.key, names=self._names(lang),
                translate=(source, self._names(source.lang), self._names(lang)))
            self._jobs[(self.key, lang)] = job
        if job.state == "done":
            return job, False
        return source, True

    def translation(self):
        """The display language's translation job, if one is running or failed."""
        job = self._jobs.get((self.key, self.viz._lang))
        return job if job is not None and job.translate is not None else None

    def can_analyse(self):
        job = self._language_job(self.viz._lang)
        return (self.digest is not None and self.path is not None
                and not (job is not None and job.state == "running"))

    def start(self):
        if not self.can_analyse():
            return False
        # Section 374.4: the text names the groups as the viewer does.
        names = self._names(self.viz._lang)
        self.job = rollout_analysis.AnalysisJob(self.digest, self.path, lang=self.viz._lang,
                                                key=self.key, names=names)
        self._jobs[(self.key, self.viz._lang)] = self.job
        self.scroll = 0
        return True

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
        if tab != "analysis" or self._text_rect is None or not self._rows:
            self._selecting = False
            return False
        kind = event.type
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
        if tab != "analysis" or dy == 0 or self._text_rect is None:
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

    def _draw_analysis(self, rect):
        viz, pg = self.viz, self.viz._pg
        x, y, w, h = rect
        # The button and the status line.
        job, other = self.shown_job()
        matches = job is not None and not other
        running = matches and job.state == "running"
        enabled = self.can_analyse()
        label = viz._t("Analyse")
        bw = viz._t_width(viz._font, "Analyse") + 16
        self._button_rect = (x + 8, y + 4, bw, 18)
        pg.draw.rect(viz._screen, (55, 55, 75) if enabled else (35, 35, 42), self._button_rect)
        pg.draw.rect(viz._screen, (110, 110, 130), self._button_rect, 1)
        self._text(label, (x + 16, y + 7), (235, 235, 245) if enabled else (110, 110, 120))
        # The copy button: the selection, or the whole text (374.8).
        can_copy = self._rows and self._shown is not None
        cw = viz._t_width(viz._font, "Copy") + 16
        self._copy_rect = (x + bw + 14, y + 4, cw, 18) if can_copy else None
        pg.draw.rect(viz._screen, (55, 55, 75) if can_copy else (35, 35, 42),
                     (x + bw + 14, y + 4, cw, 18))
        pg.draw.rect(viz._screen, (110, 110, 130), (x + bw + 14, y + 4, cw, 18), 1)
        self._text(viz._t("Copy"), (x + bw + 22, y + 7),
                   (235, 235, 245) if can_copy else (110, 110, 120))
        bw += cw + 6
        status = None
        if self.digest is None:
            status = viz._t("No digest yet: it is written when the rollout reaches its length.")
        elif self.path is None:
            status = viz._t("The rollout is running: the analysis opens at its end.")
        elif running:
            status = viz._t("Writing the analysis with claude -p ... {s} s", s=int(job.elapsed()))
        elif matches and job.state == "error":
            status = viz._t("The analysis failed: {error}", error=job.error[:160])
        elif matches and job.state == "done" and job.cached:
            status = viz._t("Analysis (saved earlier for this rollout)")
        elif matches and job.state == "done" and job.translate is not None:
            status = viz._t("Analysis translated from {language} in {s} s (claude -p)",
                            language=language_name(viz._lang, job.source_lang), s=int(job.elapsed()))
        elif matches and job.state == "done":
            status = viz._t("Analysis written in {s} s (claude -p)", s=int(job.elapsed()))
        elif other and self.translation() is not None and self.translation().state == "running":
            status = viz._t("Translating the analysis from {language} with claude -p ... {s} s",
                            language=language_name(viz._lang, job.lang),
                            s=int(self.translation().elapsed()))
        elif other and self.translation() is not None:
            status = viz._t("The translation failed: {error}", error=self.translation().error[:160])
        else:
            status = viz._t("Click Analyse to have claude -p write an analysis of this rollout.")
        if self._copied is not None and time.monotonic() - self._copied[0] < 2.5:
            status = viz._t("Copied to the clipboard.") if self._copied[1] \
                else viz._t("Copying failed: no clipboard.")
        self._text(status, (x + bw + 18, y + 7), (170, 170, 180))
        # The scrolled text: the analysis (when asked for), then the accounting.
        top = y + 28
        self._text_rect = (x, top, w, h - 30)
        shown = job if job is not None and job.state == "done" else None
        cache_key = (self.key, w, id(shown))
        if self._fonts is None:
            self._fonts = md.Fonts(pg)
        if self._wrapped is None or self._wrapped[0] != cache_key:
            self._wrapped = (cache_key, self._layout(shown, w - 28))
            self.selection, self._selecting = None, False
        rows = self._wrapped[1]
        self._rows, self._shown = rows, shown
        self._content_h = md.height(rows)
        view = h - 30
        self.scroll = max(0, min(self.scroll, max(0, self._content_h - view)))
        viz._screen.set_clip(pg.Rect(x, top, w, view))
        md.draw(viz._screen, self._fonts, rows, x + 12, top, self.scroll, view,
                cache=self._surfaces, selection=self.selection)
        viz._screen.set_clip(None)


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

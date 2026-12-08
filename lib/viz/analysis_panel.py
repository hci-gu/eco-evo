"""The inference viewer's ``budget`` and ``analysis`` tabs (section 372).

``budget``: one group at a time (chosen in the list at the right), one bar
per digest period: the inflows stacked above zero and the losses below,
in tonnes per year so a partial period compares with a whole year, a
white mark at the net change per year. A dashed line marks a live change.
The hover box shows the period's tonnes and its realised rates beside the
library's booked P, M1 and M2.

``analysis``: an Analyse button, the analysis text when one was asked for,
and the digest's accounting (``rollout_analysis.drivers_text``). The text
is written by ``claude -p`` only on a click, in a background thread, so
the window keeps answering; a status line shows the elapsed time.

The panel holds no simulation state: the viewer hands it each digest
(``LiveVisualizer.set_digest``) and a restart clears it.
"""
from lib.diagnostics import rollout_analysis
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
        self.job = None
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

    def _job_matches(self):
        return (self.job is not None and self.digest is not None
                and self.job.key == self.key and self.job.lang == self.viz._lang)

    def can_analyse(self):
        return (self.digest is not None and self.path is not None
                and not (self._job_matches() and self.job.state == "running"))

    def start(self):
        if not self.can_analyse():
            return False
        self.job = rollout_analysis.AnalysisJob(self.digest, self.path, lang=self.viz._lang,
                                                key=self.key)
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
        matches = self._job_matches()
        running = matches and self.job.state == "running"
        enabled = self.can_analyse()
        label = viz._t("Analyse")
        bw = viz._t_width(viz._font, "Analyse") + 16
        self._button_rect = (x + 8, y + 4, bw, 18)
        pg.draw.rect(viz._screen, (55, 55, 75) if enabled else (35, 35, 42), self._button_rect)
        pg.draw.rect(viz._screen, (110, 110, 130), self._button_rect, 1)
        self._text(label, (x + 16, y + 7), (235, 235, 245) if enabled else (110, 110, 120))
        status = None
        if self.digest is None:
            status = viz._t("No digest yet: it is written when the rollout reaches its length.")
        elif self.path is None:
            status = viz._t("The rollout is running: the analysis opens at its end.")
        elif running:
            status = viz._t("Writing the analysis with claude -p ... {s} s", s=int(self.job.elapsed()))
        elif matches and self.job.state == "error":
            status = viz._t("The analysis failed: {error}", error=self.job.error[:160])
        elif matches and self.job.state == "done":
            status = viz._t("Analysis written in {s} s (claude -p)", s=int(self.job.elapsed())) \
                if not self.job.cached else viz._t("Analysis (saved earlier for this rollout)")
        else:
            status = viz._t("Click Analyse to have claude -p write an analysis of this rollout.")
        self._text(status, (x + bw + 18, y + 7), (170, 170, 180))
        # The scrolled text: the analysis (when asked for), then the accounting.
        top = y + 28
        self._text_rect = (x, top, w, h - 30)
        done = matches and self.job.state == "done"
        cache_key = (self.key, viz._lang, w, done)
        if self._fonts is None:
            self._fonts = md.Fonts(pg)
        if self._wrapped is None or self._wrapped[0] != cache_key:
            self._wrapped = (cache_key, self._layout(done, w - 28))
        rows = self._wrapped[1]
        self._content_h = md.height(rows)
        view = h - 30
        self.scroll = max(0, min(self.scroll, max(0, self._content_h - view)))
        viz._screen.set_clip(pg.Rect(x, top, w, view))
        md.draw(viz._screen, self._fonts, rows, x + 12, top, self.scroll, view,
                cache=self._surfaces)
        viz._screen.set_clip(None)


    def _layout(self, done, width):
        """Rows of the analysis (Markdown, when done) and of the accounting
        (plain monospaced lines): built when the digest, language, width or
        job changes, never per frame."""
        viz, fonts = self.viz, self._fonts
        rows = []
        if done:
            rows += md.layout(md.parse(self.job.text), fonts, width)
            rows += md.layout([("gap",), ("hr",)], fonts, width)
        if self.digest is not None:
            rows += md.layout([("h", 3, viz._t("Accounting (from the digest, no model)"))],
                              fonts, width)
            mono = fonts.by_style["code"]
            for line in rollout_analysis.drivers_text(self.digest, viz._display_name):
                for part in _wrap(mono, line, width) if line else [""]:
                    row = md.Row(fonts.line_h - 2)
                    if part:
                        row.runs.append((0, part, "code", (185, 185, 195)))
                    rows.append(row)
        return rows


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


def _wrap(font, text, max_w):
    """``text`` broken at spaces into lines no wider than ``max_w``."""
    if not text:
        return [""]
    indent = len(text) - len(text.lstrip(" "))
    words = text.split(" ")
    out, line = [], ""
    for word in words:
        trial = word if not line else line + " " + word
        if font.size(trial)[0] <= max_w or not line:
            line = trial
        else:
            out.append(line)
            line = " " * (indent + 2) + word
    out.append(line)
    return out

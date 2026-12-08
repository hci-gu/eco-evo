"""A small Markdown renderer for pygame (section 374): the analysis text of
the inference viewer's analysis tab.

Block syntax: ``#``-``###`` headings, paragraphs, ``-``/``*``/``+`` and
``1.`` list items (nested by indentation, hanging indent), ``|`` tables
(a ``---`` separator row makes the first row a header), ``>`` quotes,
fenced code blocks, ``---`` rules. Inline: ``**bold**``, ``*italic*`` /
``_italic_``, ``` `code` ```. Anything else is shown as text.

``layout`` turns the text into rows of positioned runs for a width once;
``draw`` blits the rows visible in a scrolled window. No HTML, no links,
no images.
"""
import re

TEXT = (220, 220, 230)
STRONG = (250, 250, 255)
EMPH = (200, 205, 225)
CODE = (175, 215, 160)
CODE_BG = (38, 40, 48)
HEADING = {1: (240, 220, 150), 2: (232, 208, 145), 3: (215, 195, 145)}
BULLET = (150, 175, 210)
RULE = (75, 75, 92)
TABLE_HEAD_BG = (44, 46, 62)
TABLE_LINE = (66, 68, 86)
QUOTE_BAR = (110, 120, 160)

_INLINE = re.compile(r"(\*\*.+?\*\*|__.+?__|`[^`]+`|\*[^*\s][^*]*?\*|(?<![\w])_[^_\s][^_]*?_(?![\w]))")
_LIST = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


class Fonts:
    """The renderer's fonts from ``pygame.font``: a proportional face for
    prose (regular, bold, italic, bold italic), a monospaced one for code,
    and three heading sizes."""

    def __init__(self, pg, size=13):
        sans = "dejavusans,liberationsans,arial,sans"
        mono = "dejavusansmono,liberationmono,monospace"
        f = pg.font.SysFont
        self.by_style = {
            "": f(sans, size), "b": f(sans, size, bold=True),
            "i": f(sans, size, italic=True), "bi": f(sans, size, bold=True, italic=True),
            "code": f(mono, size - 1),
        }
        self.heading = {1: f(sans, size + 6, bold=True), 2: f(sans, size + 3, bold=True),
                        3: f(sans, size + 1, bold=True)}
        self.line_h = self.by_style[""].get_linesize() + 2


def inline_runs(text, base=""):
    """[(text, style)] of one line's inline markup; style is '', 'b', 'i',
    'bi' or 'code' (``base`` is added to every run but code)."""
    runs = []
    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            runs.append((text[pos:m.start()], base))
        token = m.group(0)
        if token.startswith("`"):
            runs.append((token[1:-1], "code"))
        elif token.startswith(("**", "__")):
            runs.extend(inline_runs(token[2:-2], _merge(base, "b")))
        else:
            runs.extend(inline_runs(token[1:-1], _merge(base, "i")))
        pos = m.end()
    if pos < len(text):
        runs.append((text[pos:], base))
    return [(t, s) for t, s in runs if t]


def _merge(a, b):
    s = set(a) | set(b)
    return ("b" if "b" in s else "") + ("i" if "i" in s else "")


def parse(text):
    """Blocks: ('h', level, text), ('p', text), ('li', depth, marker, text),
    ('table', rows, header), ('quote', text), ('code', lines), ('hr',),
    ('gap',)."""
    blocks = []
    lines = text.replace("\t", "    ").splitlines()
    i, para = 0, []

    def flush():
        if para:
            blocks.append(("p", " ".join(s.strip() for s in para)))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            blocks.append(("code", code))
            i += 1
            continue
        if not stripped:
            flush()
            if blocks and blocks[-1][0] != "gap":
                blocks.append(("gap",))
            i += 1
            continue
        m = _HEAD.match(stripped)
        if m:
            flush()
            blocks.append(("h", min(3, len(m.group(1))), m.group(2)))
            i += 1
            continue
        if _RULE.match(stripped) and not para:
            flush()
            blocks.append(("hr",))
            i += 1
            continue
        if stripped.startswith("|"):
            flush()
            rows, header = [], False
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if _TABLE_SEP.match(row):
                    header = len(rows) == 1
                else:
                    rows.append([c.strip() for c in row.strip("|").split("|")])
                i += 1
            blocks.append(("table", rows, header))
            continue
        m = _LIST.match(line)
        if m:
            flush()
            depth = len(m.group(1)) // 2
            marker = m.group(2)
            body = [m.group(3)]
            i += 1
            # Continuation lines: indented, not a new item or block.
            while (i < len(lines) and lines[i].strip() and lines[i].startswith(" ")
                   and not _LIST.match(lines[i]) and not lines[i].strip().startswith("|")):
                body.append(lines[i].strip())
                i += 1
            blocks.append(("li", depth, marker, " ".join(body)))
            continue
        if stripped.startswith(">"):
            flush()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append(("quote", " ".join(quote)))
            continue
        para.append(line)
        i += 1
    flush()
    return blocks


class Row:
    """One laid-out line: ``height`` px, ``runs`` [(x, text, style or
    heading level, colour)], and ``boxes`` [(x, y, w, h, colour, filled)]
    relative to the row's top."""
    __slots__ = ("height", "runs", "boxes")

    def __init__(self, height):
        self.height, self.runs, self.boxes = height, [], []


def _font(fonts, style):
    if isinstance(style, int):
        return fonts.heading[style]
    return fonts.by_style[style]


def _colour(style, base):
    if isinstance(style, int):          # a heading level
        return base
    if style == "code":
        return CODE
    if "b" in style:
        return STRONG if base == TEXT else base
    if "i" in style:
        return EMPH if base == TEXT else base
    return base


def _wrap_runs(fonts, runs, width, indent, first_x, colour, height):
    """Rows of ``runs`` wrapped to ``width`` (words kept whole unless one
    is wider than a line); the first row starts at ``first_x``, the rest at
    ``indent``."""
    rows = [Row(height)]
    x = first_x
    space = {}
    for text, style in runs:
        font = _font(fonts, style)
        sp = space.setdefault(style, font.size(" ")[0])
        words = re.split(r"(\s+)", text)
        for word in words:
            if not word:
                continue
            if word.isspace():
                if x > indent:
                    x += sp
                continue
            w = font.size(word)[0]
            if x + w > width and x > indent:
                rows.append(Row(height))
                x = indent
            rows[-1].runs.append((x, word, style, _colour(style, colour)))
            if style == "code":
                rows[-1].boxes.append((x - 2, 1, w + 4, height - 2, CODE_BG, True))
            x += w
    return rows


def layout(blocks, fonts, width):
    """[Row] of ``blocks`` for a text column ``width`` px wide."""
    lh = fonts.line_h
    out = []
    for block in blocks:
        kind = block[0]
        if kind == "gap":
            out.append(Row(lh // 2))
        elif kind == "h":
            level = block[1]
            h = fonts.heading[level].get_linesize() + 6
            if out and out[-1].height != lh // 2:
                out.append(Row(lh // 3))
            runs = [(t, level) for t, _s in inline_runs(block[2])]
            rows = _wrap_runs(fonts, runs, width, 0, 0, HEADING[level], h)
            out.extend(rows)
            if level == 1:
                line = Row(4)
                line.boxes.append((0, 1, width, 1, RULE, True))
                out.append(line)
        elif kind == "p":
            out.extend(_wrap_runs(fonts, inline_runs(block[1]), width, 0, 0, TEXT, lh))
        elif kind == "li":
            depth, marker, text = block[1], block[2], block[3]
            base = 6 + 18 * depth
            ordered = marker[0].isdigit()
            label = marker if ordered else ("•" if depth == 0 else "◦")
            mark_w = fonts.by_style[""].size(label)[0]
            indent = base + max(mark_w, 8) + 6
            rows = _wrap_runs(fonts, inline_runs(text), width, indent, indent, TEXT, lh)
            rows[0].runs.insert(0, (base, label, "b" if ordered else "", BULLET))
            out.extend(rows)
        elif kind == "quote":
            rows = _wrap_runs(fonts, inline_runs(block[1], "i"), width, 14, 14, EMPH, lh)
            for row in rows:
                row.boxes.append((3, 0, 3, row.height, QUOTE_BAR, True))
            out.extend(rows)
        elif kind == "code":
            for line in block[1] or [""]:
                row = Row(lh)
                row.boxes.append((0, 0, width, lh, CODE_BG, True))
                row.runs.append((6, line, "code", CODE))
                out.append(row)
        elif kind == "hr":
            row = Row(lh // 2 + 2)
            row.boxes.append((0, lh // 4, width, 1, RULE, True))
            out.append(row)
        elif kind == "table":
            out.extend(_table(fonts, block[1], block[2], width))
    return out


def _table(fonts, rows, header, width):
    lh = fonts.line_h
    if not rows:
        return []
    ncol = max(len(r) for r in rows)
    cells = [[inline_runs(r[c]) if c < len(r) else [] for c in range(ncol)] for r in rows]

    def run_w(runs, bold):
        return sum(_font(fonts, _merge(s, "b") if bold and s != "code" else s).size(t)[0]
                   for t, s in runs)

    pad = 8
    widths = [max(run_w(row[c], header and k == 0) for k, row in enumerate(cells)) + 2 * pad
              for c in range(ncol)]
    total = sum(widths)
    if total > width:
        # Too wide: the widest columns give way first (cells are clipped).
        over = total - width
        for c in sorted(range(ncol), key=lambda c: -widths[c]):
            cut = min(over, max(0, widths[c] - 40))
            widths[c] -= cut
            over -= cut
            if over <= 0:
                break
    out = []
    xs = [sum(widths[:c]) for c in range(ncol)]
    span = min(width, sum(widths))
    for k, row in enumerate(cells):
        r = Row(lh + 2)
        head = header and k == 0
        if head:
            r.boxes.append((0, 0, span, lh + 2, TABLE_HEAD_BG, True))
        r.boxes.append((0, lh + 1, span, 1, TABLE_LINE, True))
        for c, runs in enumerate(row):
            x = xs[c] + pad
            limit = xs[c] + widths[c] - pad
            numeric = all(re.fullmatch(r"[\s\d.,+\-−%x×/()]*", t) for t, _s in runs) and runs
            if numeric:
                x = max(x, limit - run_w(runs, head))
            for t, s in runs:
                style = _merge(s, "b") if head and s != "code" else s
                w = _font(fonts, style).size(t)[0]
                if x >= limit:
                    break
                r.runs.append((x, t, style, _colour(style, HEADING[3] if head else TEXT)))
                x += w
        out.append(r)
    top = Row(3)
    top.boxes.append((0, 1, span, 1, TABLE_LINE, True))
    return [top] + out + [Row(4)]


def draw(screen, fonts, rows, x, y, scroll, view_h, cache=None):
    """Blit the rows visible between ``scroll`` and ``scroll + view_h``
    (px into the content) at ``(x, y)``. ``cache`` (a dict) keeps the
    rendered surfaces between frames."""
    import pygame as pg
    top = 0
    for row in rows:
        if top + row.height < scroll:
            top += row.height
            continue
        if top > scroll + view_h:
            break
        ry = y + top - scroll
        for bx, by, bw, bh, colour, filled in row.boxes:
            pg.draw.rect(screen, colour, (x + bx, ry + by, bw, bh), 0 if filled else 1)
        for rx, text, style, colour in row.runs:
            key = (text, style, colour)
            surf = cache.get(key) if cache is not None else None
            if surf is None:
                surf = _font(fonts, style).render(text, True, colour)
                if cache is not None:
                    if len(cache) > 4000:
                        cache.clear()
                    cache[key] = surf
            dy = (row.height - surf.get_height()) // 2
            screen.blit(surf, (x + rx, ry + max(0, dy)))
        top += row.height


def height(rows):
    return sum(r.height for r in rows)

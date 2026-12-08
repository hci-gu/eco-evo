"""Section 374: the analysis tab's Markdown renderer (lib/viz/markdown_render.py)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.viz import markdown_render as md  # noqa: E402

SAMPLE = """# Title

Text with **bold**, *italic* and `code`.

## List
1. first
2. second
   - nested
- third
  continued

| Group | M2 | Booked |
|---|---|---|
| Whiting | 0.182 | 0.114 |

> an *interpretation*

---
```
raw | not a table
```
"""


def test_inline_runs():
    assert md.inline_runs("a **b *c* d** `e` _f_") == [
        ("a ", ""), ("b ", "b"), ("c", "bi"), (" d", "b"), (" ", ""), ("e", "code"), (" ", ""),
        ("f", "i")]
    assert md.inline_runs("snake_case_id stays") == [("snake_case_id stays", "")]


def test_parse_blocks():
    blocks = md.parse(SAMPLE)
    kinds = [b[0] for b in blocks if b[0] != "gap"]
    assert kinds == ["h", "p", "h", "li", "li", "li", "li", "table", "quote", "hr", "code"]
    items = [b for b in blocks if b[0] == "li"]
    assert [(b[1], b[2]) for b in items] == [(0, "1."), (0, "2."), (1, "-"), (0, "-")]
    assert items[-1][3] == "third continued"
    table = [b for b in blocks if b[0] == "table"][0]
    assert table[2] is True and table[1] == [["Group", "M2", "Booked"], ["Whiting", "0.182", "0.114"]]
    assert [b for b in blocks if b[0] == "code"][0][1] == ["raw | not a table"]


@pytest.fixture
def fonts(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.font.init()
    return md.Fonts(pygame)


def test_layout_wraps_within_the_width_and_draws(fonts):
    import pygame
    width = 220
    rows = md.layout(md.parse(SAMPLE + "\n" + "word " * 200), fonts, width)
    assert md.height(rows) > 0
    for row in rows:
        for x, text, style, _c in row.runs:
            if style != "code":       # a code block line may run past the width (clipped)
                assert x + md._font(fonts, style).size(text)[0] <= width + 1, text
    screen = pygame.Surface((300, 200))
    cache = {}
    md.draw(screen, fonts, rows, 0, 0, 40, 200, cache=cache)
    assert cache                      # surfaces rendered and kept for the next frame


def test_selected_text_joins_lines_blocks_and_cells(fonts):
    """Section 374.8: a copy is plain text - wrapped lines joined by a space,
    paragraphs by a blank line, list items by a newline, cells by a tab."""
    text = ("First paragraph with **bold** words " + "and more words " * 12 + "end.\n\n"
            "- item one\n- item `two`\n\n| A | B |\n|---|---|\n| 1 | 2 |")
    rows = md.layout(md.parse(text), fonts, 220)
    assert sum(1 for r in rows if r.join == " ") >= 2          # the paragraph wrapped
    start, end = md.all_positions(rows)
    copied = md.selected_text(rows, start, end)
    assert copied.startswith("First paragraph with bold words and more words and more")
    assert "end.\n\n• item one\n• item two\n\nA\tB\n1\t2" in copied
    assert md.selected_text(rows, end, start) == copied        # either drag direction
    # A position from a point and back: the part of a word after the hit.
    first = rows[0]
    x, word = first.runs[1][0], first.runs[1][1]               # "paragraph"
    pos = md.hit(rows, fonts, x + fonts.by_style[""].size(word[:4])[0] + 1, 2)
    assert pos == (0, 1, 4)
    assert md.selected_text(rows, pos, (0, 1, len(word))) == word[4:]
    assert md.selected_text(rows, pos, pos) == ""

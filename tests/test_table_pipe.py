import pymupdf
import pymupdf4llm
from pymupdf4llm.helpers import utils


ROWS = [
    ["Operator", "Meaning", "Example"],
    ["a | b", "bitwise or", "x|y"],
    ["==", "equal", "1 == 1"],
]


def _make_table_document():
    """One page with a ruled 3x3 table whose cells contain "|" characters."""
    document = pymupdf.open()
    page = document.new_page()
    x0, y0, width, height = 72, 100, 150, 24
    for r, row in enumerate(ROWS):
        for c, text in enumerate(row):
            rect = pymupdf.Rect(
                x0 + c * width, y0 + r * height, x0 + (c + 1) * width, y0 + (r + 1) * height
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y0 + 16), text, fontsize=11)
    return document


def test_table_to_markdown_escapes_pipes():
    md = utils.table_to_markdown([["a|b", "c"], ["|x|", None]])
    assert md.splitlines() == ["|a\\|b|c|", "|---|---|", "|\\|x\\|||", ""]


def test_to_markdown_table_cells_with_pipes_keep_their_columns():
    md = pymupdf4llm.to_markdown(_make_table_document())
    assert "|Operator|Meaning|Example|" in md
    assert "|a \\| b|bitwise or|x\\|y|" in md
    assert "|==|equal|1 == 1|" in md

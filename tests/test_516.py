from copy import deepcopy

import pymupdf
import pytest
from pymupdf4llm.helpers.get_text_lines import get_raw_lines


@pytest.fixture
def split_word_page():
    with pymupdf.open() as document:
        page = document.new_page()
        fontsize = 11
        page.insert_text((72, 100), "pro", fontsize=fontsize)
        split_x = 72 + pymupdf.get_text_length("pro", fontsize=fontsize)
        page.insert_text((split_x, 100), "perly", fontsize=fontsize, color=(1, 0, 0))
        yield page, split_x


def test_get_raw_lines_can_reuse_blocks(split_word_page):
    page, _ = split_word_page
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    original = deepcopy(blocks)

    first = get_raw_lines(blocks=blocks, clip=page.rect)
    assert [span["text"] for _, spans in first for span in spans] == ["properly"]

    second = get_raw_lines(blocks=blocks, clip=page.rect)

    assert [span["text"] for _, spans in second for span in spans] == ["properly"]
    assert second == first
    assert blocks == original


def test_get_raw_lines_does_not_change_clipped_spans(split_word_page):
    page, split_x = split_word_page
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    original = deepcopy(blocks)
    clip = pymupdf.Rect(split_x, 0, page.rect.x1, page.rect.y1)

    lines = get_raw_lines(blocks=blocks, clip=clip)

    assert [span["text"] for _, spans in lines for span in spans] == ["perly"]
    assert blocks == original

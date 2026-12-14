import re
import unicodedata
from pathlib import Path

import pymupdf
import pymupdf4llm
import pytest


def normalized(text):
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def test_keep_customer_slide():
    # Unmodified full fixture from https://github.com/pymupdf/PyMuPDF/pull/5345
    pdf = Path(__file__).with_name("test_5343_full.pdf")
    with pymupdf.open(pdf) as doc:
        blocks = doc[0].get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)["blocks"]
        phrases = {
            normalized(span["text"])
            for block in blocks for line in block.get("lines", []) for span in line["spans"]
            if span["alpha"] == 0 and len(normalized(span["text"])) >= 5
        }
    assert len(phrases) == 28
    default = pymupdf4llm.to_markdown(pdf, use_ocr=False)
    keep = pymupdf4llm.to_markdown(pdf, invisible_text="KEEP", use_ocr=False)
    default_text, keep_text = normalized(default), normalized(keep)
    assert sum(phrase in default_text for phrase in phrases) == 1
    assert all(phrase in keep_text for phrase in phrases)
    assert pymupdf4llm.to_markdown(
        pdf, invisible_text="KEEP_UNLESS_VISIBLE_TEXT_EXISTS", use_ocr=False
    ) == default


def test_forward_policy_only_when_supplied(monkeypatch):
    from pymupdf.layout import InvisibleText

    calls = []
    get_layout = pymupdf.Page.get_layout

    def record(page, **kwargs):
        calls.append(kwargs.copy())
        return get_layout(page, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_layout", record)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Visible text")
        for mode in [None, *InvisibleText]:
            options = {} if mode is None else {"invisible_text": mode}
            pymupdf4llm.to_markdown(doc, use_ocr=False, **options)
            assert calls.pop() == {"return_raw": True, **options}
        with pytest.raises(ValueError, match="invisible|InvisibleText"):
            pymupdf4llm.to_markdown(doc, invisible_text="INVALID", use_ocr=False)


def test_ignore_requires_layout(monkeypatch):
    monkeypatch.setattr(pymupdf4llm, "_use_layout", False)
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Visible")
        with pytest.raises(ValueError, match="Layout"):
            pymupdf4llm.to_markdown(doc, invisible_text="IGNORE")


@pytest.mark.parametrize("hidden", [{"render_mode": 3}, {"fill_opacity": 0}])
def test_ignore_mixed_line_in_markdown(hidden):
    with pymupdf.open() as doc:
        page = doc.new_page()
        x = 72
        for word, options in [("Left", {}), ("Secret", hidden), ("Right", {})]:
            page.insert_text((x, 72), word, fontsize=12, **options)
            x += pymupdf.get_text_length(word, fontsize=12) + 1
        keep = pymupdf4llm.to_markdown(doc, invisible_text="KEEP", use_ocr=False)
        assert "Secret" in keep
        chunks = pymupdf4llm.to_markdown(
            doc, invisible_text="IGNORE", use_ocr=False, page_chunks=True
        )
        md = chunks[0]["text"]
        assert "Left" in md and "Right" in md
        assert "Secret" not in md


@pytest.mark.parametrize("table_output", ["markdown", "html"])
def test_ignore_in_table_cells(table_output):
    with pymupdf.open(Path(__file__).with_name("test_sce_150_1.pdf")) as doc:
        # Append an invisible value to the first row of the existing table.
        doc[0].insert_text((270, 65), "HiddenCell", fontsize=8, render_mode=3)
        kwargs = dict(table_output=table_output, use_ocr=False)
        keep = pymupdf4llm.to_markdown(doc, invisible_text="KEEP", **kwargs)
        md = pymupdf4llm.to_markdown(doc, invisible_text="IGNORE", **kwargs)
        assert "HiddenCell" in keep and "HiddenCell" not in md
        assert "FIXED_INV_INC_FACTOR" in md and "8.39%" in md
        assert ("<table" in md) == (table_output == "html")

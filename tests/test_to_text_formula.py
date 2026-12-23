from pymupdf4llm.helpers.document_layout import LayoutBox, PageLayout, ParsedDocument


def test_to_text_keeps_formula_text():
    """to_text() must output the text lines of formula boxes."""
    textlines = [{"bbox": (72, 72, 200, 84), "spans": [{"text": "E = mc2 (1)"}]}]
    box = LayoutBox(72, 72, 200, 84, "formula", textlines=textlines)
    document = ParsedDocument(pages=[PageLayout(1, 595, 842, [box])])
    assert "E = mc2 (1)" in document.to_text()

"""Picture images must not contain the text which OCR writes into the page."""

import pymupdf
import pytest

import pymupdf4llm
from pymupdf4llm.helpers.document_layout import parse_document

if not pymupdf4llm._use_layout:
    pytest.skip("pymupdf.layout not available", allow_module_level=True)

DPI = 100


def _make_doc():
    src = pymupdf.open()
    p = src.new_page(width=400, height=250)
    p.draw_rect(pymupdf.Rect(40, 40, 360, 210), color=None, fill=(0.2, 0.4, 0.8))
    picture = p.get_pixmap(dpi=144).tobytes("png")

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Quarterly report", fontsize=20)
    page.insert_textbox(
        pymupdf.Rect(72, 90, 540, 200),
        "This report shows the sales of the last four quarters. " * 6,
        fontsize=11,
    )
    page.insert_image(pymupdf.Rect(100, 230, 500, 480), stream=picture)
    return doc


def _fake_ocr(page, dpi=150, language="eng", keep_ocr_text=False, **kwargs):
    # visible text written into the picture area, as OCR does
    page.insert_text((200, 360), "OCR TEXT", fontsize=30, color=(1, 0, 0))


@pytest.mark.parametrize("option", ["embed_images", "write_images"])
def test_picture_image_is_from_before_ocr(tmp_path, option):
    doc = _make_doc()
    parsed = parse_document(
        doc,
        force_ocr=True,
        ocr_function=_fake_ocr,
        image_dpi=DPI,
        image_path=str(tmp_path),
        **{option: True},
    )
    boxes = [b for b in parsed.pages[0].boxes if b.boxclass == "picture"]
    assert len(boxes) == 1
    clip = pymupdf.Rect(boxes[0].x0, boxes[0].y0, boxes[0].x1, boxes[0].y1)

    if option == "embed_images":
        image = pymupdf.Pixmap(boxes[0].image)
    else:
        (path,) = tmp_path.iterdir()
        image = pymupdf.Pixmap(str(path))

    expected = _make_doc()[0].get_pixmap(clip=clip, dpi=DPI)
    assert (image.width, image.height) == (expected.width, expected.height)
    assert (image.xres, image.yres) == (DPI, DPI)
    assert image.samples == expected.samples
    # the OCR text did reach the page
    assert doc[0].get_pixmap(clip=clip, dpi=DPI).samples != expected.samples

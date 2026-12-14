"""Chart-to-table step (use_chart / chart_engine) - no chart model needed.

A fake engine returns fixed detections and a fixed table. Detections are
taken from the picture boxes of a plain parse, so the tests do not depend
on exact layout coordinates.
"""

import importlib.machinery
import json
import sys
import types

import pymupdf
import pytest

import pymupdf4llm
from pymupdf4llm.chart import pymupdf_chart_api
from pymupdf4llm.helpers import document_layout
from pymupdf4llm.helpers.document_layout import (
    LayoutBox,
    PageLayout,
    _chart_crops,
    _picture_lines_for_md,
    _span_repeats_cells,
    _chart_cell_words,
    parse_document,
)

if not pymupdf4llm._use_layout:
    pytest.skip("pymupdf.layout not available", allow_module_level=True)

ROWS = [["Quarter", "Value"], ["Q1", "60"], ["Q2", "120"], ["Q3", "90"], ["Q4", "180"]]
TABLE_MD = (
    "|Quarter|Value|\n|---|---|\n|Q1|60|\n|Q2|120|\n|Q3|90|\n|Q4|180|"
)
CHART_BEGIN = "<!-- Start of chart table -->"
CHART_END = "<!-- End of chart table -->"
PIC_BEGIN = "<!-- Start of picture text -->"
PIC_END = "<!-- End of picture text -->"
PAGE = pymupdf.paper_rect("letter")


# ── test documents ──────────────────────────────────────────────────


def _image_png(bars=True, w=400, h=250):
    src = pymupdf.open()
    p = src.new_page(width=w, height=h)
    p.draw_rect(p.rect, color=(0, 0, 0), fill=(1, 1, 1))
    if bars:
        for i, v in enumerate([60, 120, 90, 180]):
            x = 40 + i * 80
            p.draw_rect(
                pymupdf.Rect(x, h - 30 - v, x + 40, h - 30),
                color=None,
                fill=(0.2, 0.4, 0.8),
            )
        p.draw_line((30, h - 30), (w - 10, h - 30))
        p.draw_line((30, 10), (30, h - 30))
    else:
        p.draw_circle((w / 2, h / 2), h / 3, color=None, fill=(0.3, 0.7, 0.3))
    return p.get_pixmap(dpi=144).tobytes("png")


def _chart_page(doc, photo_below=False):
    page = doc.new_page(width=PAGE.width, height=PAGE.height)
    page.insert_text((72, 72), "Quarterly report", fontsize=20)
    page.insert_textbox(
        pymupdf.Rect(72, 90, 540, 200),
        "This report shows the sales of the last four quarters. " * 6,
        fontsize=11,
    )
    page.insert_image(pymupdf.Rect(100, 230, 500, 480), stream=_image_png())
    page.insert_text((240, 250), "Sales by quarter", fontsize=10)
    for i, q in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        page.insert_text((150 + i * 80, 470), q, fontsize=9)
    page.insert_text((105, 300), "Units", fontsize=8)
    page.insert_textbox(
        pymupdf.Rect(72, 520, 540, 600),
        "The numbers above are preliminary and subject to change. " * 5,
        fontsize=11,
    )
    if photo_below:
        page.insert_image(
            pymupdf.Rect(200, 630, 400, 750), stream=_image_png(bars=False)
        )
        page.insert_text((290, 700), "Q1", fontsize=12)


def _text_page(doc):
    page = doc.new_page(width=PAGE.width, height=PAGE.height)
    page.insert_textbox(
        pymupdf.Rect(72, 72, 540, 300), "Only text on this page. " * 30, fontsize=11
    )


def _save(tmp_path, name, *builders):
    doc = pymupdf.open()
    for build in builders:
        build(doc)
    path = tmp_path / name
    doc.save(path)
    return str(path)


@pytest.fixture
def chart_pdf(tmp_path):
    """Page 1: a chart with picture text. Page 2: text only."""
    return _save(tmp_path, "chart.pdf", _chart_page, _text_page)


@pytest.fixture
def two_chart_pdf(tmp_path):
    return _save(tmp_path, "two.pdf", _chart_page, _chart_page)


@pytest.fixture
def photo_pdf(tmp_path):
    """A chart and, below it, a non-chart picture with the text 'Q1'."""
    return _save(tmp_path, "photo.pdf", lambda d: _chart_page(d, photo_below=True))


def _parse(path, **kwargs):
    return parse_document(path, use_ocr=False, force_text=True, **kwargs)


def _pictures(path, pno=0):
    parsed = _parse(path)
    return [
        pymupdf.Rect(b.x0, b.y0, b.x1, b.y1)
        for b in parsed.pages[pno].boxes
        if b.boxclass == "picture"
    ]


class FakeEngine:
    """detect() returns 'regions' (points) in pixels of the page image."""

    def __init__(self, regions=(), rows=ROWS, markdown=TABLE_MD, error=None):
        self.regions = list(regions)
        self.rows = rows
        self.markdown = markdown
        self.error = error
        self.detected = []  # (irect, samples) per call
        self.converted = []

    def detect(self, pixmap):
        self.detected.append((tuple(pixmap.irect), pixmap.samples))
        zoom = max(pixmap.width, pixmap.height) / max(PAGE.width, PAGE.height)
        return [
            (r.x0 * zoom, r.y0 * zoom, r.x1 * zoom, r.y1 * zoom, 0.9)
            for r in self.regions
        ]

    def convert(self, pixmap):
        self.converted.append((tuple(pixmap.irect), pixmap.samples))
        if self.error is not None:
            raise self.error
        return self.rows, self.markdown


def _picture_text(md):
    return md[md.index(PIC_BEGIN) : md.index(PIC_END)]


def _md(path, **kwargs):
    return pymupdf4llm.to_markdown(path, use_ocr=False, **kwargs)


# ── feature off and no-op paths ─────────────────────────────────────


def test_off_is_byte_identical(chart_pdf):
    engine = FakeEngine(_pictures(chart_pdf))
    off = dict(use_chart=False, chart_engine=engine)
    assert _md(chart_pdf, **off) == _md(chart_pdf)
    assert pymupdf4llm.to_json(chart_pdf, use_ocr=False, **off) == pymupdf4llm.to_json(
        chart_pdf, use_ocr=False
    )
    assert pymupdf4llm.to_text(chart_pdf, use_ocr=False, **off) == pymupdf4llm.to_text(
        chart_pdf, use_ocr=False
    )
    plain = _parse(chart_pdf)
    parsed = _parse(chart_pdf, **off)
    assert parsed.to_chunks().to_json() == plain.to_chunks().to_json()
    assert not engine.detected and not engine.converted
    assert '"chart"' not in pymupdf4llm.to_json(chart_pdf, use_ocr=False, **off)


def test_to_text_ignores_chart_options(chart_pdf):
    engine = FakeEngine(_pictures(chart_pdf))
    text = pymupdf4llm.to_text(chart_pdf, use_ocr=False, use_chart=True, chart_engine=engine)
    assert text == pymupdf4llm.to_text(chart_pdf, use_ocr=False)
    assert not engine.detected


def test_detect_only_on_pages_with_pictures(chart_pdf):
    engine = FakeEngine()
    md = _md(chart_pdf, use_chart=True, chart_engine=engine)
    assert len(engine.detected) == 1  # page 2 has no picture box
    assert not engine.converted  # nothing detected
    assert md == _md(chart_pdf)


# ── chart table in the outputs ──────────────────────────────────────


def test_markdown_json_text(chart_pdf):
    engine = FakeEngine(_pictures(chart_pdf))
    off = _md(chart_pdf)
    md = _md(chart_pdf, use_chart=True, chart_engine=engine)
    assert len(engine.converted) == 1
    assert md.count(CHART_BEGIN) == 1
    assert CHART_BEGIN + "\n\n" + TABLE_MD + "\n\n" + CHART_END + "\n\n" in md
    assert md.index(PIC_END) < md.index(CHART_BEGIN)
    # duplicates left out of the picture text, title and unit kept
    pic = _picture_text(md)
    assert "Q1" not in pic and "Q4" not in pic
    assert "Sales by quarter" in pic and "Units" in pic
    assert "Q1" in _picture_text(off)
    # nothing else changed
    assert md.replace(CHART_BEGIN + "\n\n" + TABLE_MD + "\n\n" + CHART_END + "\n\n", "").replace(
        pic, _picture_text(off)
    ) == off

    data = json.loads(
        pymupdf4llm.to_json(chart_pdf, use_ocr=False, use_chart=True, chart_engine=FakeEngine(_pictures(chart_pdf)))
    )
    charts = [b for p in data["pages"] for b in p["boxes"] if "chart" in b]
    assert len(charts) == 1
    box = charts[0]
    assert box["boxclass"] == "picture"
    assert box["chart"]["extract"] == ROWS
    assert box["chart"]["markdown"] == TABLE_MD
    assert (box["chart"]["row_count"], box["chart"]["col_count"]) == (5, 2)
    assert box["chart"]["score"] == pytest.approx(0.9)
    spans = [s["text"] for l in box["textlines"] for s in l["spans"]]
    assert "Q1" in spans  # textlines are not modified

    parsed = _parse(
        chart_pdf, use_chart=True, chart_engine=FakeEngine(_pictures(chart_pdf))
    )
    plain = _parse(chart_pdf)
    assert parsed.to_text() == plain.to_text()
    assert parsed.to_chunks().to_json() == plain.to_chunks().to_json()


def test_page_chunks_range_includes_table(chart_pdf):
    parsed = _parse(
        chart_pdf, use_chart=True, chart_engine=FakeEngine(_pictures(chart_pdf))
    )
    chunk = parsed.to_markdown(page_chunks=True)[0]
    (pic,) = [b for b in chunk["page_boxes"] if b["class"] == "picture"]
    start, stop = pic["pos"]
    text = chunk["text"][start:stop]
    assert text.endswith(CHART_END + "\n\n")
    assert PIC_BEGIN in text and CHART_BEGIN in text


def test_text_outside_handed_region_stays(photo_pdf):
    pictures = _pictures(photo_pdf)
    assert len(pictures) == 2
    chart, photo = sorted(pictures, key=lambda r: r.y0)
    engine = FakeEngine([chart])
    md = _md(photo_pdf, use_chart=True, chart_engine=engine)
    assert len(engine.converted) == 1
    pics = md.split(PIC_BEGIN)[1:]
    assert "Q1" not in pics[0].split(PIC_END)[0]
    assert "Q1" in pics[1].split(PIC_END)[0]  # same as a cell, but not seen by the model


# ── failures ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "error, calls", [(ValueError("bad image"), 2), (RuntimeError("no GPU"), 1)]
)
def test_conversion_failure(two_chart_pdf, error, calls):
    engine = FakeEngine(_pictures(two_chart_pdf), error=error)
    md = _md(two_chart_pdf, use_chart=True, chart_engine=engine)
    assert md == _md(two_chart_pdf)
    assert len(engine.converted) == calls  # RuntimeError stops conversion


def test_detection_failure(chart_pdf):
    engine = FakeEngine(error=None)
    engine.detect = lambda pixmap: 1 / 0
    assert _md(chart_pdf, use_chart=True, chart_engine=engine) == _md(chart_pdf)


@pytest.mark.parametrize(
    "rows, markdown", [([], ""), ([["Year", "Sales"]], "|Year|Sales|\n|---|---|")]
)
def test_table_without_data_row(chart_pdf, rows, markdown):
    engine = FakeEngine(_pictures(chart_pdf), rows=rows, markdown=markdown)
    assert _md(chart_pdf, use_chart=True, chart_engine=engine) == _md(chart_pdf)
    assert len(engine.converted) == 1


# ── images handed to the engine ─────────────────────────────────────


def test_images_are_from_before_ocr(chart_pdf):
    original = pymupdf.open(chart_pdf)
    region = _pictures(chart_pdf)[0]

    def fake_ocr(page, dpi=150, language="eng", keep_ocr_text=False, **kwargs):
        # visible text written into the chart area, as OCR does
        page.insert_text((200, 400), "OCR TEXT", fontsize=30, color=(1, 0, 0))

    engine = FakeEngine([region])
    doc = pymupdf.open(chart_pdf)
    parsed = parse_document(
        doc, force_text=True, force_ocr=True, ocr_function=fake_ocr, use_chart=True, chart_engine=engine
    )
    chart = [b.chart for b in parsed.pages[0].boxes if hasattr(b, "chart")][0]

    zoom = 1024 / max(PAGE.width, PAGE.height)
    page_ref = original[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    assert engine.detected[0] == (tuple(page_ref.irect), page_ref.samples)

    clip = pymupdf.Rect(chart["bbox"])
    ref = original[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False)
    after = doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False)
    assert engine.converted[0] == (tuple(ref.irect), ref.samples)
    assert after.samples != ref.samples  # the OCR text is on the page now


def test_no_image_from_before_ocr(chart_pdf, monkeypatch):
    def fake_ocr(page, dpi=150, language="eng", keep_ocr_text=False, **kwargs):
        pass

    kwargs = dict(force_text=True, force_ocr=True, ocr_function=fake_ocr)
    engine = FakeEngine(_pictures(chart_pdf))
    plain = parse_document(chart_pdf, **kwargs).to_markdown()
    monkeypatch.setattr(document_layout, "_page_before_ocr", lambda page: None)
    parsed = parse_document(chart_pdf, use_chart=True, chart_engine=engine, **kwargs)
    assert parsed.to_markdown() == plain  # parsing goes on without charts
    assert not engine.detected and not engine.converted


# ── rejected and missing ────────────────────────────────────────────


def test_to_chunks_rejects_chart_options(chart_pdf):
    for kwargs in ({"use_chart": True}, {"chart_engine": FakeEngine()}):
        with pytest.raises(TypeError, match="use_chart|chart_engine"):
            pymupdf4llm.to_chunks(chart_pdf, **kwargs)


def test_batch_rejects_chart_options(chart_pdf):
    with pytest.raises(ValueError, match="chart options"):
        pymupdf4llm.convert_batch([chart_pdf], options={"use_chart": True})


def test_missing_package(chart_pdf, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf_chart", None)
    with pytest.raises(ValueError, match="pymupdf_chart"):
        _parse(chart_pdf, use_chart=True)


def test_bad_engine(chart_pdf):
    with pytest.raises(ValueError, match="chart_engine"):
        _parse(chart_pdf, use_chart=True, chart_engine=object())


# ── adapter ─────────────────────────────────────────────────────────


@pytest.fixture
def fake_chart_module(monkeypatch):
    module = types.ModuleType("pymupdf_chart")
    module.__spec__ = importlib.machinery.ModuleSpec("pymupdf_chart", None)
    module.images = []

    def detect_charts(image, threshold=0.5):
        module.images.append(image)
        h, w = image.shape[:2]
        return [types.SimpleNamespace(bbox=(0.0, 0.0, float(w), float(h)), score=0.75)]

    def chart_to_table(image):
        module.images.append(image)
        return types.SimpleNamespace(
            rows=tuple(tuple(r) for r in ROWS), raw="", to_markdown=lambda: TABLE_MD
        )

    module.detect_charts = detect_charts
    module.chart_to_table = chart_to_table
    monkeypatch.setitem(sys.modules, "pymupdf_chart", module)
    return module


def test_adapter(fake_chart_module):
    page = pymupdf.open().new_page(width=100, height=50)
    page.draw_rect(pymupdf.Rect(10, 10, 20, 20), color=None, fill=(1, 0, 0))
    pix = page.get_pixmap(alpha=False)
    assert pymupdf_chart_api.available()
    assert pymupdf_chart_api.detect(pix) == [(0.0, 0.0, 100.0, 50.0, 0.75)]
    rows, markdown = pymupdf_chart_api.convert(pix)
    assert rows == ROWS and markdown == TABLE_MD
    image = fake_chart_module.images[0]
    assert image.shape == (50, 100, 3) and str(image.dtype) == "uint8"
    assert image.tobytes() == pix.samples


def test_default_engine(chart_pdf, fake_chart_module):
    md = _md(chart_pdf, use_chart=True)
    assert CHART_BEGIN + "\n\n" + TABLE_MD in md
    assert len(fake_chart_module.images) == 2  # one page image, one chart image


# ── rule P and the duplicate rule ───────────────────────────────────


def _pic(*r):
    return (*r, "picture")


def test_rule_p_no_growth():
    boxes = [_pic(100, 100, 300, 300), (100, 320, 300, 400, "text")]
    det = [(pymupdf.Rect(110, 110, 290, 290), 0.9)]
    assert _chart_crops(PAGE, boxes, det) == {0: (pymupdf.Rect(100, 100, 300, 300), 0.9)}
    # growth up to 1.1 times keeps the box
    det = [(pymupdf.Rect(95, 100, 305, 300), 0.8)]
    assert _chart_crops(PAGE, boxes, det) == {0: (pymupdf.Rect(100, 100, 300, 300), 0.8)}


def test_rule_p_growth():
    boxes = [_pic(100, 100, 300, 300)]
    det = [(pymupdf.Rect(90, 100, 330, 300), 0.9)]
    assert _chart_crops(PAGE, boxes, det) == {0: (pymupdf.Rect(90, 100, 330, 300), 0.9)}


def test_rule_p_piece_of_held_chart():
    boxes = [_pic(100, 100, 300, 300), _pic(120, 120, 180, 180)]
    det = [(pymupdf.Rect(100, 100, 300, 300), 0.9)]
    assert _chart_crops(PAGE, boxes, det) == {0: (pymupdf.Rect(100, 100, 300, 300), 0.9)}


def test_rule_p_pieces_of_unheld_chart():
    boxes = [_pic(100, 100, 290, 300), _pic(300, 100, 500, 300)]
    det = [(pymupdf.Rect(100, 100, 510, 300), 0.7)]
    assert _chart_crops(PAGE, boxes, det) == {0: (pymupdf.Rect(100, 100, 510, 300), 0.7)}


def test_rule_p_box_outside_page():
    boxes = [_pic(-50, 700, 300, 900)]
    det = [(pymupdf.Rect(0, 700, 300, 792), 0.9)]
    crops = _chart_crops(PAGE, boxes, det)
    assert crops == {0: (pymupdf.Rect(0, 700, 300, 792), 0.9)}


def test_rule_p_empty_detections_and_small_boxes():
    boxes = [_pic(100, 100, 300, 300), _pic(400, 400, 403, 600)]
    dets = [
        (pymupdf.Rect(100, 100, 100, 300), 0.9),  # zero area
        (pymupdf.Rect(700, 0, 800, 100), 0.9),  # outside the page
        (pymupdf.Rect(400, 400, 403, 600), 0.9),  # box under 4 pt
    ]
    assert _chart_crops(PAGE, boxes, dets) == {}


def test_span_rule():
    cells = _chart_cell_words([["Region", "North  America"], ["Q1", "2020"]])
    assert _span_repeats_cells("Q1", cells)
    assert _span_repeats_cells("q1 2020", cells)
    assert _span_repeats_cells("north america", cells)
    assert not _span_repeats_cells("North", cells)  # part of a cell
    assert not _span_repeats_cells("Q1 total", cells)
    assert not _span_repeats_cells(" ", cells)


def test_picture_lines_for_md():
    def span(text, x0, x1, y=10):
        return {"text": text, "bbox": (x0, y, x1, y + 10)}

    lines = [
        {"bbox": (0, 10, 100, 20), "spans": [span("Title", 0, 40), span("Q1", 50, 60)]},
        {"bbox": (0, 30, 100, 40), "spans": [span("Q1", 0, 20, 30), span("Q2", 30, 50, 30)]},
        {"bbox": (0, 60, 100, 70), "spans": [span("Q1", 0, 20, 60)]},  # outside
    ]
    box = LayoutBox(0, 0, 100, 100, "picture", textlines=lines)
    chart_box = LayoutBox(0, 0, 100, 100, "picture")
    chart_box.chart = {"bbox": [0, 0, 100, 50], "extract": ROWS}
    page = PageLayout(1, 100, 100, boxes=[chart_box, box])
    before = json.dumps(lines)
    result = _picture_lines_for_md(page, box)
    assert [[s["text"] for s in l["spans"]] for l in result] == [["Title"], ["Q1"]]
    assert json.dumps(lines) == before  # input not modified
    page.boxes[0] = LayoutBox(0, 0, 100, 100, "picture")
    assert _picture_lines_for_md(page, box) is lines  # no chart on the page

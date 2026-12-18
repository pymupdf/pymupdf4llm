import time

import pymupdf
import pymupdf4llm
from pymupdf4llm.helpers.pymupdf_rag import is_significant


def test_is_significant_edge_cases():
    box = pymupdf.Rect(0, 0, 100, 100)

    # Empty paths or only the outer box itself are not significant
    assert is_significant(box, []) is False
    assert is_significant(box, [{"rect": pymupdf.Rect(0, 0, 100, 100)}]) is False

    # Paths outside box are ignored
    assert is_significant(box, [{"rect": pymupdf.Rect(150, 150, 180, 180)}]) is False

    # All inner paths sharing box width (horizontal rules/bands) are not significant
    horiz_paths = [
        {"rect": pymupdf.Rect(0, 20, 100, 30)},
        {"rect": pymupdf.Rect(0, 50, 100, 60)},
    ]
    assert is_significant(box, horiz_paths) is False

    # All inner paths sharing box height (vertical rules/bands) are not significant
    vert_paths = [
        {"rect": pymupdf.Rect(20, 0, 30, 100)},
        {"rect": pymupdf.Rect(50, 0, 60, 100)},
    ]
    assert is_significant(box, vert_paths) is False

    # Inner paths strictly in the outer 2.5% border do not intersect the 90% interior
    border_only = [
        {"rect": pymupdf.Rect(0.2, 0.2, 2.0, 2.0)},
        {"rect": pymupdf.Rect(98.0, 98.0, 99.8, 99.8)},
    ]
    assert is_significant(box, border_only) is False

    # Diverse inner path intersecting the 90% interior is significant
    interior = [
        {"rect": pymupdf.Rect(20, 20, 50, 50)},
    ]
    assert is_significant(box, interior) is True


def _make_two_page_vector_pdf(heavy_paths=1200):
    doc = pymupdf.open()

    # Page 0: heavy vector drawing page
    p0 = doc.new_page(width=612, height=792)
    p0.insert_text((72, 60), "Heavy Figure Page", fontsize=16)
    p0.insert_text((72, 90), "Body text above dense vector plot.", fontsize=11)
    s0 = p0.new_shape()
    for i in range(heavy_paths):
        x = 50 + (i % 60) * 8
        y = 120 + (i // 60) * 8
        s0.draw_rect(pymupdf.Rect(x, y, x + 5, y + 5))
        s0.finish(color=(0, 0, 0), width=0.5)
    s0.commit()

    # Page 1: normal page with a small graphic
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((72, 60), "Normal Page", fontsize=16)
    p1.insert_text((72, 90), "Regular paragraph text on page two.", fontsize=11)
    s1 = p1.new_shape()
    s1.draw_rect(pymupdf.Rect(72, 130, 172, 200))
    s1.finish(color=(0, 0, 0), width=0.5)
    s1.draw_rect(pymupdf.Rect(90, 145, 140, 180))
    s1.finish(color=(0, 0, 0), width=0.5)
    s1.commit()

    return doc


def test_graphics_limit_skips_collect_styles_only_on_heavy_page(monkeypatch):
    pymupdf4llm.use_layout(False)
    try:
        doc = _make_two_page_vector_pdf(heavy_paths=800)
        try:
            bboxlog_calls = []
            textpage_flags = {}

            orig_get_bboxlog = pymupdf.Page.get_bboxlog
            orig_get_textpage = pymupdf.Page.get_textpage

            def spy_bboxlog(self, *args, **kwargs):
                bboxlog_calls.append(self.number)
                return orig_get_bboxlog(self, *args, **kwargs)

            def spy_textpage(self, *args, **kwargs):
                flags = kwargs.get("flags", args[0] if args else 0)
                textpage_flags.setdefault(self.number, []).append(flags)
                return orig_get_textpage(self, *args, **kwargs)

            monkeypatch.setattr(pymupdf.Page, "get_bboxlog", spy_bboxlog)
            monkeypatch.setattr(pymupdf.Page, "get_textpage", spy_textpage)

            # 1. With graphics_limit=200, get_bboxlog() is called at most once
            #    per page (reused across OCR check and graphics limit), page 0
            #    exceeds limit -> drops TEXT_COLLECT_STYLES, page 1 stays below
            #    limit -> keeps TEXT_COLLECT_STYLES.
            md_limited = pymupdf4llm.to_markdown(doc, graphics_limit=200)
            assert "Heavy Figure Page" in md_limited
            assert "Body text above dense vector plot." in md_limited
            assert "Normal Page" in md_limited
            assert "Regular paragraph text on page two." in md_limited
            assert bboxlog_calls == [0, 1]
            assert not (textpage_flags[0][-1] & pymupdf.TEXT_COLLECT_STYLES)
            assert bool(textpage_flags[1][-1] & pymupdf.TEXT_COLLECT_STYLES)

            # 2. With ignore_alpha=True and graphics_limit=None, get_bboxlog() is skipped
            bboxlog_calls.clear()
            md_skip = pymupdf4llm.to_markdown(
                doc, ignore_alpha=True, ignore_graphics=True, table_strategy=None
            )
            assert "Heavy Figure Page" in md_skip
            assert "Normal Page" in md_skip
            assert bboxlog_calls == []
        finally:
            doc.close()
    finally:
        pymupdf4llm.use_layout(True)


def test_many_vector_clusters_not_quadratic():
    pymupdf4llm.use_layout(False)
    try:
        doc = pymupdf.open()
        try:
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 60), "Multi-cluster Vector Benchmark", fontsize=16)
            shape = page.new_shape()
            cols = 15
            for c in range(120):
                cx = 30 + (c % cols) * 36
                cy = 100 + (c // cols) * 36
                shape.draw_rect(pymupdf.Rect(cx, cy, cx + 24, cy + 24))
                shape.finish(color=(0, 0, 0), width=0.5)
                for k in range(20):
                    dx = (k % 5) * 3.0
                    dy = (k // 5) * 4.0
                    shape.draw_rect(
                        pymupdf.Rect(cx + 2 + dx, cy + 2 + dy, cx + 6 + dx, cy + 6 + dy)
                    )
                    shape.finish(color=(0, 0, 0), width=0.5)
            shape.commit()

            t0 = time.monotonic()
            md = pymupdf4llm.to_markdown(doc, table_strategy=None)
            elapsed = time.monotonic() - t0
            assert "Multi-cluster Vector Benchmark" in md
            assert elapsed < 5.0, f"Expected fast cluster filtering, took {elapsed:.2f}s"
        finally:
            doc.close()
    finally:
        pymupdf4llm.use_layout(True)

"""Chart engine based on package pymupdf_chart.

detect(pixmap)  -> [(x0, y0, x1, y1, score)] in pixels of the pixmap.
convert(pixmap) -> (rows, markdown) of the table behind one chart image,
                   header row first; empty when no table was recognized.

pymupdf_chart and numpy are imported inside the functions, so importing this
module does not need them.
"""

import importlib.util


def available():
    """Return True if package pymupdf_chart is installed."""
    return importlib.util.find_spec("pymupdf_chart") is not None


def _to_array(pixmap):
    """Return the RGB pixmap as a numpy array of shape (H, W, 3)."""
    import numpy as np

    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, 3
    )


def detect(pixmap, threshold=0.5):
    """Detect the charts on a page image."""
    from pymupdf_chart import detect_charts

    return [
        (*region.bbox, region.score)
        for region in detect_charts(_to_array(pixmap), threshold=threshold)
    ]


def convert(pixmap):
    """Recognize the table behind one chart image."""
    from pymupdf_chart import chart_to_table

    table = chart_to_table(_to_array(pixmap))
    return [list(row) for row in table.rows], table.to_markdown()

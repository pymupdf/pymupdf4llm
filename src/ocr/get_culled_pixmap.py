import math
import os

import pymupdf
from pymupdf import mupdf

# maximum pixel count for OCR, default 10 millions
MAX_PIXELS = int(os.getenv("PYMUPDF_MAX_OCRSIZE", 10)) * 10**6


def max_dpi_for_page(mediabox, max_pixels: int = 0) -> int:
    """
    Compute the maximum integer DPI such that
    page.get_pixmap(dpi=dpi) has < max_pixels pixels.
    """
    w_pt = mediabox[2] - mediabox[0]
    h_pt = mediabox[3] - mediabox[1]

    if w_pt <= 0 or h_pt <= 0:
        return 0

    # a = width_in_inches, b = height_in_inches
    a = w_pt / 72
    b = h_pt / 72

    dpi_est = math.sqrt(max_pixels / (a * b))
    return int(dpi_est)


def pixmap_is_empty(pix, tolerance=8):
    """Detect whether the pixmap is "almost" unicolor.

    A pixmap is empty if all its pixels are practically identical.
    We check whether the tolerance is never exceeded.
    """
    colors = pix.color_count(colors=True)  # all color tripels and their counts

    if len(colors) <= 1:  # No more than 1 color exists: done.
        return True

    dominant = max(colors, key=colors.get)  # the most frequent color

    # If all colors are similar to the dominant one within the tolerance,
    # consider the pixmap empty.
    return all(
        max(abs(rgb[i] - dominant[i]) for i in range(3)) <= tolerance for rgb in colors
    )


def get_pixmap(displaylist, dpi=150, rects=None, tolerance=8):
    """Make a pixmap from the page ignoring text in the rects."""
    mediabox = displaylist.rect
    if not rects:
        rects = [mediabox]
    max_dpi = max_dpi_for_page(mediabox, max_pixels=MAX_PIXELS)
    if dpi > max_dpi:
        pymupdf.message(
            f"Page too large for {dpi=}, reducing to dpi={max_dpi}. Results may be impaired."
        )
        dpi = max_dpi

    # Matrix for desired DPI
    ctm = mupdf.fz_make_matrix(dpi / 72, 0, 0, dpi / 72, 0, 0)

    # Returns a RGB fz_pixmap
    pm = mupdf.fz_new_pixmap_from_display_list_culling_text2(
        displaylist,
        ctm,
        mupdf.fz_device_rgb(),
        0,
        [mupdf.ll_fz_make_rect(*r) for r in rects],
    )

    # Convert to a PyMuPDF pixmap
    pix = pymupdf.Pixmap(pm, 0)
    pix.set_dpi(dpi, dpi)
    empty = pixmap_is_empty(pix, tolerance=tolerance)
    return pix, empty

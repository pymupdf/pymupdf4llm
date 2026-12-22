import math
import os

import pymupdf
import pymupdf4llm
import pytest


REPLACEMENT_UNICODE = chr(0xFFFD)
g_root = os.path.normpath(f'{__file__}/../..')

def _ocr_tesseract_available():
    try:
        tesseract = pymupdf.get_tessdata() 
    except Exception:
        tesseract = None
    return bool(tesseract)


def _ocr_rapidocr_onnxruntime_available():
    try:
        import rapidocr_onnxruntime
    except Exception:
        rapidocr_onnxruntime = None
    return bool(rapidocr_onnxruntime)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("gray", [0, 255])
def test_ocr_fft_ratio(gray):
    from pymupdf4llm.ocr.compute_ocr_features import compute_features

    with pymupdf.open() as doc:
        page = doc.new_page(width=128, height=128)
        pix = pymupdf.Pixmap(pymupdf.csGRAY, 128, 128, bytes([gray]) * 128**2, False)
        page.insert_image(page.rect, pixmap=pix)
        blocks = page.get_text("dict")["blocks"]
        features = compute_features(blocks, page.rect, page)

    # A constant image has only a DC coefficient. For black that too is zero.
    assert features["img_black_ratio"] == (1 if gray == 0 else 0)
    assert features["img_fft_energy"] == gray
    if gray == 0:
        # The OCR model expects a missing feature for a flat spectrum.
        assert math.isnan(features["img_fft_ratio"])
    else:
        assert features["img_fft_ratio"] == pytest.approx(gray * 128**2 / 1e-6)


def test_ocr_1():
    if pymupdf.mupdf_version_tuple < (1, 28):
        print(f'test_ocr_1(): not running because {pymupdf.mupdf_version=} < 1.28.')
        return
    print()
    path = os.path.normpath(f'{g_root}//tests/test_ocr_loremipsum_FFFD.pdf')
    md = pymupdf4llm.to_markdown(path)
    with open(f'{g_root}/tests/out_test_ocr_1.md', 'w', encoding='utf-8') as f:
        f.write(md)
    if _ocr_tesseract_available() or _ocr_rapidocr_onnxruntime_available():
        assert REPLACEMENT_UNICODE not in md
    else:
        assert REPLACEMENT_UNICODE in md

def test_ocr_2():
    print()
    path = os.path.normpath(f'{g_root}/tests/test_ocr_loremipsum_FFFD.pdf')
    md = pymupdf4llm.to_markdown(path, use_ocr=False)
    with open(f'{g_root}/tests/out_test_ocr_2.md', 'w', encoding='utf-8') as f:
        f.write(md)
    assert REPLACEMENT_UNICODE in md

def test_ocr_3():
    if pymupdf.mupdf_version_tuple < (1, 28):
        print(f'test_ocr_3(): not running because {pymupdf.mupdf_version=} < 1.28.')
        return
    print()
    path = os.path.normpath(f'{g_root}/tests/test_ocr_loremipsum_svg.pdf')
    md = pymupdf4llm.to_markdown(path)
    md_no_ocr = pymupdf4llm.to_markdown(path, use_ocr=False)
    with open(f'{g_root}/tests/out_test_ocr_3.md', 'w') as f:
        f.write(md)
    with open(f'{g_root}/tests/out_test_ocr_3_no_ocr.md', 'w', encoding='utf-8') as f:
        f.write(md_no_ocr)
    if _ocr_tesseract_available():
        assert len(md_no_ocr) < len(md)
    else:
        md_no_ocr == md

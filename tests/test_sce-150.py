from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pymupdf
import pymupdf4llm
import pytest
from packaging.version import Version


@pytest.fixture
def ocr_engines():
    try:
        tessdata = pymupdf.get_tessdata()
    except RuntimeError as exc:
        pytest.skip(f"Tesseract data unavailable: {exc}")
    if not tessdata or not (Path(tessdata) / "eng.traineddata").is_file():
        pytest.skip("Tesseract English language data is required")

    try:
        rapidocr_version = tuple(map(int, version("rapidocr").split(".")))
    except PackageNotFoundError:
        pytest.skip("RapidOCR is not installed")
    if rapidocr_version < (3, 10, 0):
        pytest.skip(f"RapidOCR >= 3.10.0 is required (found {rapidocr_version})")


def test_sce_150_1():
    """Correct sequence of MD stylings."""
    filename = Path(__file__).parent / "test_sce_150_1.pdf"
    # Original file in sce issue 150
    # https://github.com/user-attachments/files/29166862/SERFF_CA_random_pages.1_page1434.pdf
    expected = (
        (Path(__file__).parent / "test_sce_150_1.expected.md").read_bytes().decode()
    )
    expected = expected.replace("\r", "")  # For github windows.
    md = pymupdf4llm.to_markdown(
        filename,
        write_images=False,
        embed_images=False,
        header=True,
        footer=True,
    )
    actual = Path(__file__).parent / "test_sce_150_1.actual.md"
    actual.write_bytes(md.encode())
    assert md == expected


def test_sce_150_2(ocr_engines):
    """Table recognition on OCR'd page."""
    filename = Path(__file__).parent / "test_sce_150_2.pdf"
    # Original file in sce issue 150
    # https://github.com/user-attachments/files/29166863/sim_new-york-times_the-new-york-times_2007-11-04_157_contents.pdf
    expected = (
        (Path(__file__).parent / "test_sce_150_2.expected.md").read_bytes().decode()
    )
    expected = expected.replace("\r", "")  # For github windows.
    md = pymupdf4llm.to_markdown(
        filename,
        write_images=False,
        embed_images=False,
        header=True,
        footer=True,
    )
    actual = Path(__file__).parent / "test_sce_150_2.actual.md"
    actual.write_bytes(md.encode())
    assert md == expected


def test_sce_150_3(ocr_engines):
    """No new OCR if old text layer should be kept."""
    filename = Path(__file__).parent / "test_sce_150_3.pdf"
    # Original file in sce issue 150
    # https://github.com/user-attachments/files/29166852/text_ocr__inr.pdf
    expected = (
        (Path(__file__).parent / "test_sce_150_3.expected.md").read_bytes().decode()
    )
    expected = expected.replace("\r", "")  # For github windows.
    md = pymupdf4llm.to_markdown(
        filename,
        write_images=False,
        embed_images=False,
        header=True,
        footer=True,
    )

    actual = Path(__file__).parent / "test_sce_150_3.actual.md"
    actual.write_bytes(md.encode())

    assert md == expected

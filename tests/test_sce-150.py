import pymupdf4llm
import pymupdf
from pathlib import Path
import subprocess
import sys
import importlib.metadata


def get_rapidocr_vsn():
    try:
        rapidocr_vsn = importlib.metadata.version("rapidocr")
    except importlib.metadata.PackageNotFoundError:
        rapidocr_vsn = None
    return rapidocr_vsn


def get_tessdata():
    try:
        tessdata = pymupdf.get_tessdata()
    except Exception:
        tessdata = None
    return tessdata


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


def test_sce_150_2():
    """Table recognition on OCR'd page."""
    tessdata = get_tessdata()
    rapidocr_vsn = get_rapidocr_vsn()
    if not tessdata or not rapidocr_vsn or not rapidocr_vsn.startswith("3.10"):
        print("Not testing 'test_sce_150_2'")
        return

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


def test_sce_150_3():
    """No new OCR if old text layer should be kept."""
    tessdata = get_tessdata()
    rapidocr_vsn = get_rapidocr_vsn()
    if not tessdata or not rapidocr_vsn or not rapidocr_vsn.startswith("3.10"):
        print("Not testing 'test_sce_150_3'")
        return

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

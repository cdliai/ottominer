import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import asyncio

from ottominer.extractors.universal import UniversalVDI

class TestUniversalVDI:

    def test_estimate_confidence(self):
        vdi = UniversalVDI()
        
        assert vdi._estimate_confidence("") == 0.0
        assert vdi._estimate_confidence("short") == 0.1
        assert vdi._estimate_confidence("this is a valid piece of text with no strange replacements") >= 0.95
        assert vdi._estimate_confidence("testtesttest\ufffd\ufffd\ufffd") < 0.95

    @patch("ottominer.extractors.universal._run_ocr_backend_sync")
    def test_process_page_async_high_confidence(self, mock_ocr, tmp_path):
        import pymupdf
        pdf_path = tmp_path / "dummy.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(pdf_path))
        doc.close()
        
        # Stream A returns high confidence text
        mock_ocr.side_effect = ["High confidence text that should bypass stream B.", "Stream B text"]
        
        vdi = UniversalVDI()
        result = asyncio.run(vdi._process_page_async(str(pdf_path)))
        
        assert result == "High confidence text that should bypass stream B."
        # Because Stream B is cancelled or its result is ignored

    @patch("ottominer.extractors.universal._run_ocr_backend_sync")
    def test_process_page_async_low_confidence(self, mock_ocr, tmp_path):
        import pymupdf
        pdf_path = tmp_path / "dummy.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(pdf_path))
        doc.close()
        
        # Stream A returns low confidence, Stream B returns good text
        # To simulate this, we need the first call to return low confidence text
        def side_effect(backend_name, *args, **kwargs):
            if backend_name == "kraken":
                return "low"
            return "Good stream B text."
            
        mock_ocr.side_effect = side_effect
        
        vdi = UniversalVDI(config={"vdi": {"stream_a": "kraken", "stream_b": "mistral"}})
        # Disable layout to simplify test
        vdi.enable_layout = False
        
        result = asyncio.run(vdi._process_page_async(str(pdf_path)))
        
        assert result == "Good stream B text."


def _blank_pdf(path, pages=2):
    import pymupdf
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    doc.save(str(path))
    doc.close()
    return path


class TestUniversalVDIExtract:

    def test_pages_are_joined_with_real_newlines(self, tmp_path):
        pdf = _blank_pdf(tmp_path / "two_pages.pdf")
        vdi = UniversalVDI()

        async def fake_page(page_path):
            return "page one" if page_path.endswith("page_0.pdf") else "page two"

        with patch.object(vdi, "_process_page_async", side_effect=fake_page):
            text = vdi.extract(pdf)

        assert text == "page one\n\npage two"
        assert "\\n" not in text

    def test_extract_works_inside_running_event_loop(self, tmp_path):
        # e.g. calling the sync API from a Jupyter cell
        pdf = _blank_pdf(tmp_path / "one_page.pdf", pages=1)
        vdi = UniversalVDI()

        async def fake_page(page_path):
            return "ok"

        async def caller():
            return vdi.extract(pdf)

        with patch.object(vdi, "_process_page_async", side_effect=fake_page):
            assert asyncio.run(caller()) == "ok"


def test_warns_when_no_ocr_backend_can_run(tmp_path, caplog, monkeypatch):
    import logging

    # the CLI turns off propagation on the package logger; make sure caplog
    # (attached to the root logger) still sees the record whatever ran before
    monkeypatch.setattr(logging.getLogger("ottominer"), "propagate", True)

    pdf = _blank_pdf(tmp_path / "scan.pdf", pages=1)  # no text layer -> OCR path
    vdi = UniversalVDI()
    unavailable = MagicMock()
    unavailable.is_available.return_value = False

    async def fake_page(page_path):
        return None

    with patch("ottominer.extractors.universal.get_backend", return_value=unavailable), \
            patch.object(vdi, "_process_page_async", side_effect=fake_page), \
            caplog.at_level(logging.WARNING):
        assert vdi.extract(pdf) == ""

    assert "neither OCR backend can run" in caplog.text


def test_extract_leaves_the_callers_event_loop_alone(tmp_path):
    import warnings

    pdf = _blank_pdf(tmp_path / "one.pdf", pages=1)
    vdi = UniversalVDI()

    async def fake_page(page_path):
        return "ok"

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        with patch.object(vdi, "_process_page_async", side_effect=fake_page):
            assert vdi.extract(pdf) == "ok"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            assert asyncio.get_event_loop() is loop
    finally:
        asyncio.set_event_loop(None)
        loop.close()

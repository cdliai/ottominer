import unittest
from pathlib import Path
import tempfile
from ottominer.core.environment import env

class TestCLI(unittest.TestCase):
    def setUp(self):
        """Set up test environment"""
        self.test_dir = Path(tempfile.mkdtemp())
        self.input_dir = self.test_dir / 'input'
        self.output_dir = self.test_dir / 'output'
        
        # Create test directories
        self.input_dir.mkdir(parents=True)
        self.output_dir.mkdir(parents=True)
    
    def test_cli_setup(self):
        """Test CLI environment setup"""
        # Test directory attributes
        self.assertTrue(hasattr(env, 'CLI_DIR'))
        self.assertTrue(hasattr(env, 'COMPLETION_DIR'))
        self.assertTrue(hasattr(env, 'CONFIG_DIR'))
        
        # Test directory existence
        self.assertTrue(env.CLI_DIR.exists())
        self.assertTrue(env.COMPLETION_DIR.exists())
        self.assertTrue(env.CONFIG_DIR.exists())
        
        # Test config file creation
        config_file = env.CONFIG_DIR / 'config.json'
        self.assertTrue(config_file.exists())
    
    def tearDown(self):
        """Clean up test environment"""
        import shutil
        shutil.rmtree(self.test_dir)

def test_extract_output_can_be_analyzed(sample_pdf, tmp_path):
    """`ottominer extract` writes .txt; `ottominer analyze` must accept it."""
    import json
    from ottominer.cli.main import main

    out = tmp_path / "out"
    assert main(["extract", "-i", str(sample_pdf), "-o", str(out)]) == 0
    assert (out / "sample.txt").exists()

    assert main(["analyze", "-i", str(out), "-o", str(out),
                 "--analyzers", "semantic,genre"]) == 0
    result = json.loads((out / "sample.json").read_text(encoding="utf-8"))
    assert result["tokens"], "text from extract should be tokenized"
    assert result["register"] in {"formal", "informal", "mixed", "unknown"}

    # re-running on the same folder should pick sample.json, not analyze twice
    from ottominer.cli.main import _collect_analyze_inputs
    assert [p.name for p in _collect_analyze_inputs(out)] == ["sample.json"]


def test_ocr_backend_choices_are_real_backends():
    from ottominer.cli.main import OCR_BACKEND_CHOICES
    from ottominer.extractors.ocr import get_backend

    for name in OCR_BACKEND_CHOICES:
        if name != "auto":
            get_backend(name)  # raises ValueError for unknown names


def test_run_passes_ocr_backend_to_extractor():
    from ottominer.cli.main import create_parser, _vdi_config
    from ottominer.extractors.universal import UniversalVDI

    args = create_parser().parse_args(["run", "-i", "x.pdf", "--ocr-backend", "tesseract"])
    vdi = UniversalVDI(_vdi_config(args))
    assert vdi.stream_a_name == "tesseract"

    args = create_parser().parse_args(
        ["extract", "-i", "x.pdf", "--ocr-backend", "ollama", "--ocr-model", "llava"]
    )
    vdi = UniversalVDI(_vdi_config(args))
    assert vdi.stream_a_name == "ollama"
    assert vdi.stream_a_config == {"model": "llava"}


def test_run_with_figures_and_no_html(sample_pdf, tmp_path):
    from ottominer.cli.main import main

    out = tmp_path / "run"
    rc = main(["run", "-i", str(sample_pdf), "-o", str(out),
               "--analyzers", "semantic,genre", "--figures", "--dpi", "50",
               "--no-html"])
    assert rc == 0
    assert (out / "sample.json").exists()
    assert not (out / "report.html").exists()
    assert list(out.glob("*.png")), "--figures should write PNG figures"


def test_workers_flag_sizes_the_ocr_process_pool():
    from unittest.mock import patch
    from ottominer.cli.main import create_parser, _vdi_config
    from ottominer.extractors.universal import UniversalVDI

    args = create_parser().parse_args(["extract", "-i", "x.pdf", "--workers", "3"])
    assert UniversalVDI(_vdi_config(args)).workers == 3

    # os.cpu_count() may return None in containers
    with patch("ottominer.extractors.universal.os.cpu_count", return_value=None):
        assert UniversalVDI().workers == 1

    # no flag, 0 or a negative value -> default of half the CPUs
    with patch("ottominer.extractors.universal.os.cpu_count", return_value=8):
        for argv in ([], ["--workers", "0"], ["--workers", "-2"]):
            args = create_parser().parse_args(["extract", "-i", "x.pdf", *argv])
            assert UniversalVDI(_vdi_config(args)).workers == 4


def test_version_flag(capsys):
    import pytest
    import ottominer
    from ottominer.cli.main import main

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"ottominer {ottominer.__version__}"

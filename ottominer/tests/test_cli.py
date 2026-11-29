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

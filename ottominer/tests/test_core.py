import unittest
from pathlib import Path
import tempfile
import shutil
from ottominer.core.environment import env
from ottominer.core.data_manager import data_manager

class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_dir = Path(tempfile.mkdtemp())
        cls.test_data = {
            "test_category": ["item1", "item2"]
        }
        
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.test_dir)
        
    def test_environment(self):
        """Test environment setup and path management"""
        # Test critical paths exist
        self.assertTrue(env.PROJECT_ROOT.exists())
        self.assertTrue(env.CLI_DIR.exists())
        self.assertTrue(env.CORE_DIR.exists())
        self.assertTrue(env.FDATA_DIR.exists())
        self.assertTrue(env.OUTPUT_DIR.exists())
        
        # Test user-specific paths
        self.assertTrue(env.COMPLETION_DIR.exists())
        self.assertTrue(env.CONFIG_DIR.exists())
        
        # Test path relationships
        self.assertEqual(env.CLI_DIR, env.PROJECT_ROOT / 'cli')
        self.assertEqual(env.CORE_DIR, env.PROJECT_ROOT / 'core')
        self.assertEqual(env.FDATA_DIR, env.PROJECT_ROOT / 'fdata')
        self.assertEqual(env.OUTPUT_DIR, env.USER_DIR / 'output')
        
    def test_data_manager(self):
        """Test data manager functionality"""
        # Test data loading. Use a scratch copy so the test never writes
        # into the packaged fdata/core_data.json.
        tmp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        scratch = tmp_dir / 'core_data.json'
        shutil.copy(env.FDATA_DIR / 'core_data.json', scratch)
        data_manager.load_data(scratch)
        
        # Test that we can add and retrieve markers
        test_data = {'test_marker1', 'test_marker2'}
        data_manager.add_markers('test_category', 'test_subcategory', test_data)
        
        # Verify retrieval works
        retrieved = data_manager.get_markers('test_category', 'test_subcategory')
        self.assertEqual(retrieved, test_data)

def test_writable_dirs_live_outside_the_package(tmp_path, monkeypatch):
    """Nothing should be created inside the installed package directory."""
    from ottominer.core.environment import Environment

    monkeypatch.setenv("OTTOMINER_HOME", str(tmp_path / "home"))
    e = Environment()
    for d in (e.OUTPUT_DIR, e.CACHE_DIR, e.LOG_DIR, e.CONFIG_DIR):
        assert d.exists()
        assert tmp_path in d.parents
        assert e.PROJECT_ROOT not in d.parents


def test_unwritable_home_does_not_break_import(tmp_path, monkeypatch):
    import pytest
    from ottominer.core.environment import Environment

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")  # mkdir under a file fails with an OSError
    monkeypatch.setenv("OTTOMINER_HOME", str(blocker / "home"))
    with pytest.warns(RuntimeWarning, match="OTTOMINER_HOME"):
        Environment()


def test_relative_ottominer_home_is_made_absolute(tmp_path, monkeypatch):
    from ottominer.core.environment import Environment

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OTTOMINER_HOME", "rel-home")
    e = Environment()
    assert e.USER_DIR.is_absolute()
    assert e.USER_DIR == (tmp_path / "rel-home").resolve()

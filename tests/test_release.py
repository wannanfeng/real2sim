"""Public checkout tests. No downloads or simulator launches."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase

import demo
from tools import prepare


class ReleaseTest(TestCase):
    def test_saved_press_checks(self):
        record = demo.check_bundle()
        self.assertEqual((record["frames"], record["channels"]), (488, 14))
        self.assertEqual(len(record["events"]), 10)
        self.assertFalse(record["saved_scene"]["accepted"])
        self.assertEqual(record["saved_scene"]["tracking"]["unknown"], 24)

    def test_missing_or_edited_source_is_an_error(self):
        with TemporaryDirectory() as path:
            folder = Path(path)/"demo"
            shutil.copytree(demo.DEMO, folder)
            (folder/"switches.json").write_text("{}")
            with self.assertRaises(ValueError):
                demo.check_bundle(folder)

    def test_all_registered_recording_pins(self):
        from v11.evidence import TASKS
        for task, episodes in TASKS.items():
            for episode in episodes:
                catalog, items = prepare.select(task, episode)
                self.assertEqual(len(items), 8)
                self.assertIn(f"raw/episode_{episode:06d}.parquet", items)
        with TemporaryDirectory() as path:
            from v11.sensors import _index
            prepare.register(Path(path), catalog)
            self.assertEqual(len(_index(Path(path))), len(catalog["files"]))

    def test_no_replacement_and_no_network(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"recording"
            with self.assertRaises(FileNotFoundError):
                prepare.install(dest, "unavailable", "https://example.invalid", True)
            dest.write_bytes(b"existing data")
            with self.assertRaises(ValueError):
                prepare.install(dest, "changed", "https://example.invalid", False)
            self.assertEqual(dest.read_bytes(), b"existing data")

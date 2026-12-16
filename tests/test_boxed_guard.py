import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/grpo'))
import boxed_guard as guard


class GuardTest(unittest.TestCase):
    def test_hash_and_metadata(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            data = folder / 'train.parquet'
            manifest = folder / 'manifest.json'
            data.write_bytes(b'fixture')
            sha = hashlib.sha256(data.read_bytes()).hexdigest()
            meta = dict(train_prompts=guard.ROWS, format='pro-boxed-v1', train_sha256=sha)
            manifest.write_text(json.dumps(meta))
            with patch.object(guard, 'DATA', sha), patch.object(guard, 'META', hashlib.sha256(manifest.read_bytes()).hexdigest()):
                self.assertEqual(guard.validate(folder), guard.ROWS)
                data.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    guard.validate(folder)
                data.write_bytes(b'fixture')
                manifest.write_text(json.dumps(dict(meta, format='raw')))
                with self.assertRaises(ValueError):
                    guard.validate(folder)

    def test_reward(self):
        def exact(completions, solution):
            return [int(a[0]['content'] == b) for a, b in zip(completions, solution)]
        guard.check_reward(exact)
        for score in (0, 1, None):
            with self.assertRaises(ValueError):
                guard.check_reward(lambda **kw: [score] * len(kw['solution']))

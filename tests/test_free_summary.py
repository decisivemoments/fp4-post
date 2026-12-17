import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/grpo/fixed_svd'))
from free_summary import read


class Panel(unittest.TestCase):
    def test_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'manifest.json').write_text(json.dumps({'panel':list(range(128))}))
            (root/'paired').mkdir()
            dest = root/'paired/450-D-rounded.jsonl'
            rows = [dict(prompt_id=i,generation=j,token_ids=[42,151643],length=2,stop_id=151643,
                         terminated=True,reward=int(j==0),group_hits=1) for i in range(128) for j in range(8)]
            def save():
                dest.write_text('\n'.join(map(json.dumps,rows)))
            save()
            self.assertEqual(read(root,'rounded')[1],rows)
            rows[0]['token_ids'][0] = 151645
            save()
            with self.assertRaises(AssertionError):
                read(root,'rounded')

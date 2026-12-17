from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/grpo'))
from qwen_protocol import DualStopMixin, STOPS, configure


class FakeTRL:
    def _generate_single_turn(self, legacy):
        a, b = STOPS
        result = ([[1,a,b],[2,b,b],[3,4,5],[b,a,b]], [[0,1,2]]*4, {})
        return ([[b,1]], *result) if legacy else result


class Trainer(DualStopMixin, FakeTRL):
    pass


class Stops(unittest.TestCase):
    def test_trim(self):
        a, b = STOPS
        for legacy in [True, False]:
            result = Trainer()._generate_single_turn(legacy)
            self.assertEqual(result[-3], [[1,a],[2,b],[3,4,5],[b]])
            self.assertEqual(result[-2], [[0,1],[0,1],[0,1,2],[0]])
            if legacy:
                self.assertEqual(result[0], [[b,1]])

    def test_config(self):
        args = SimpleNamespace(chat_template_kwargs=None, generation_kwargs={'top_k': 0})
        configure(args)
        self.assertEqual(args.chat_template_kwargs, {'enable_thinking': False})
        self.assertEqual(args.generation_kwargs, {'top_k': 0, 'eos_token_id': list(STOPS)})

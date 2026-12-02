import sys
from pathlib import Path
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from ltlf_teacher import Teacher, dataset, labels, trace_key, metrics


class TeacherTests(unittest.TestCase):
    def test_labels_follow_strict_order_and_endpoints(self):
        u = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], dtype=bool)
        self.assertTrue(labels(u)[6])
        self.assertFalse(labels(u[::-1])[6])
        self.assertFalse(labels(u[:1])[1])
        self.assertFalse(labels(u[:1])[4])
        self.assertTrue(labels(u[:1])[3])

    def test_pairs_and_semantic_split_separation(self):
        data = dataset(19, {'train': [32, 4, 8], 'validation': [16, 4, 8]})
        seen = set()
        for split in data.values():
            for i in range(0, len(split['x']), 2):
                n = split['lengths'][i]
                a, b = split['x'][i, :n], split['x'][i+1, :n]
                np.testing.assert_array_equal(a[::-1], b)
                np.testing.assert_array_equal(labels(a), split['y'][i])
                np.testing.assert_array_equal(labels(b), split['y'][i+1])
                key = trace_key(a)
                self.assertNotIn(key, seen)
                seen.add(key)

    def test_padding_invariance_and_no_position_control(self):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        torch.backends.mha.set_fastpath_enabled(False)
        x = torch.randn(1, 5, 5)
        length = torch.tensor([5])
        for positional in (True, False):
            model = Teacher(positional=positional).eval()
            with torch.no_grad():
                a = model(x, length)
                padded = torch.cat((x, torch.full((1, 4, 5), 999.)), dim=1)
                torch.testing.assert_close(a, model(padded, length), atol=2e-6, rtol=2e-6)
                if not positional:
                    torch.testing.assert_close(a, model(x.flip(1), length), atol=2e-6, rtol=2e-6)

    def test_controls_share_initial_parameters(self):
        torch.manual_seed(7)
        a = Teacher(True)
        torch.manual_seed(7)
        b = Teacher(False)
        for name, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[name], atol=0, rtol=0)

    def test_pair_metric_detects_bag_baseline(self):
        # Every pair has opposite labels. Constant scores must incur 50% error.
        y = np.tile(np.array([[False]*8, [True]*8]), (4, 1))
        result = metrics(np.ones_like(y, dtype=float), y)
        self.assertEqual(result['order_pair_error'], .5)
        self.assertEqual(result['order_pair_both_correct'], 0.)


if __name__ == '__main__':
    unittest.main()

import os
import tempfile
import unittest

import numpy as np
import torch

from ogb.lsc import WikiKG90Mv2Evaluator


class WikiKG90Mv2EvaluatorTest(unittest.TestCase):
    def setUp(self):
        self.evaluator = WikiKG90Mv2Evaluator()

    def test_negative_padding_preserves_ranks_and_input_order(self):
        # Hits at ranks one and three and one miss. IDs can recur across rows.
        scores = [[4, 9, 1], [9, 1, 4], [9, 1, 2]]
        rows = np.full((3, 10), -1, dtype=np.int64)
        rows[:, :3] = scores
        for predictions in (rows.copy(), torch.from_numpy(rows.copy())):
            inputs = {'h,r->t': {'t_pred_top10': predictions, 't': np.array([4, 4, 4])}}
            self.assertAlmostEqual(self.evaluator.eval(inputs)['mrr'], (1 + 1/3) / 3)
            np.testing.assert_array_equal(predictions, rows)

    def test_nonadjacent_duplicate_zero_invalidates_the_whole_batch(self):
        rows = torch.arange(10).repeat(3, 1)
        rows[-1, -1] = 0
        inputs = {'h,r->t': {'t_pred_top10': rows, 't': torch.ones(3, dtype=torch.long)}}
        self.assertEqual(self.evaluator.eval(inputs)['mrr'], 0)

    def test_submission_accepts_tensor_or_array_and_rejects_duplicate_ids(self):
        for mode, size in [('test-challenge', 10000), ('test-dev', 15000)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                rows = np.tile(np.arange(10), (size, 1))
                rows[:, 3:] = -1
                predictions = torch.from_numpy(rows.copy()) if mode == 'test-challenge' else rows[:, ::-1]
                inputs = {'h,r->t': {'t_pred_top10': predictions}}
                self.evaluator.save_test_submission(inputs, directory, mode)
                path = os.path.join(directory, 't_pred_wikikg90m-v2_' + mode + '.npz')
                with np.load(path) as saved:
                    self.assertEqual(saved['t_pred_top10'].dtype, np.int32)
                    np.testing.assert_array_equal(saved['t_pred_top10'], predictions)

                predictions[-1, 0] = predictions[-1, -1] = 0
                with self.assertRaisesRegex(AssertionError, 'duplicated tail'):
                    self.evaluator.save_test_submission(inputs, directory, mode)

import unittest

import numpy as np

from ogb.linkproppred import Evaluator


class TestMRR(unittest.TestCase):
    def test_mismatched_rows(self):
        evaluator = Evaluator(name='ogbl-citation2')
        with self.assertRaisesRegex(RuntimeError, 'one row'):
            evaluator.eval({
                'y_pred_pos': np.array([0.8, 0.2]),
                'y_pred_neg': np.array([[0.1, 0.3]]),
            })

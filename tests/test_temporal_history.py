import unittest

import numpy as np

from src.temporal_history import history_features


def compute(rows):
    return history_features(*np.asarray(rows, dtype=np.int64).T)


class TemporalHistoryTest(unittest.TestCase):
    def test_same_minute_and_future_rows_never_change_features(self):
        rows = [  # time, sender, receiver, paid, received, pay currency, recv currency
            (0, 1, 0, 100, 100, 0, 0),
            (60, 0, 1, 100, 100, 0, 0),
            (60, 0, 1, 999, 999, 0, 0),
            (61, 0, 1, 999, 999, 0, 0),
            (62, 10, 11, 500, 500, 1, 1),
        ]
        full, names = compute(rows)
        for i in range(1, len(rows) + 1):
            prefix, _ = compute(rows[:i])
            np.testing.assert_array_equal(full[:i], prefix)
        reverse = names.index('reverse_pair_log_count_60m')
        direct = names.index('direct_pair_log_count_60m')
        np.testing.assert_allclose(full[:, reverse], [0, np.log(2), np.log(2), 0, 0])
        np.testing.assert_allclose(full[:, direct], [0, 0, 0, np.log(3), 0])
        np.testing.assert_array_equal(full[-1, [direct, reverse]], [0, 0])

    def test_previous_amount_is_matched_by_currency_and_direction(self):
        matrix, names = compute([
            (0, 1, 0, 100, 100, 0, 0),
            (1, 1, 0, 999, 999, 1, 1),
            (2, 0, 1, 100, 100, 0, 0),
            (3, 0, 1, 100, 100, 2, 2),
        ])
        gap = names.index('sender_prior_receipt_amount_gap')
        age = names.index('sender_prior_receipt_log_age')
        self.assertEqual(matrix[2, gap], 0)
        self.assertAlmostEqual(matrix[2, age], np.log(3), places=6)
        self.assertEqual(matrix[3, gap], -1)
        self.assertEqual(matrix[3, age], 0)

    def test_unsorted_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'time-sorted'):
            compute([(1, 0, 1, 100, 100, 0, 0), (0, 0, 1, 100, 100, 0, 0)])

import math
import unittest

from band_targets import CENTERS, OLD_CENTERS, two_hot, expectation, encode_soft, decode_soft, with_identity, decode_identity


class ScalarDistributionContract(unittest.TestCase):
    def test_all_scores_preserve_expectation(self):
        for n in range(10001):
            score = n / 100
            q = decode_soft(encode_soft(two_hot(score)))
            self.assertAlmostEqual(sum(q), 1.)
            self.assertAlmostEqual(expectation(q), score, places=11)
            self.assertLessEqual(sum(x > 0 for x in q), 2)

    def test_old_token_mapping_and_exact_centers(self):
        self.assertEqual(CENTERS[:10], OLD_CENTERS)
        for index, score in enumerate(CENTERS):
            self.assertEqual(two_hot(score), [float(i == index) for i in range(11)])

    def test_interpolation_examples(self):
        q = two_hot(15)
        self.assertEqual((q[10], q[0]), (.5, .5))
        q = two_hot(40)
        self.assertEqual((q[0], q[1], q[10]), (.5, .5, 0.))
        q = two_hot(97)
        self.assertAlmostEqual(q[7], 1/3)
        self.assertAlmostEqual(q[8], 2/3)

    def test_invalid_scores_are_not_silently_clamped(self):
        for score in [None, True, '30', -1, 101, math.inf, -math.inf, math.nan]:
            with self.assertRaises(ValueError):
                two_hot(score)

    def test_malformed_channel_fails_closed(self):
        for channel in ['', 'q:' + ','.join(['0.1']*10), 'q11:' + ','.join(['0']*11),
                        'q11:' + ','.join(['nan']*11)]:
            with self.assertRaises(ValueError):
                decode_soft(channel)

    def test_evaluation_identity_does_not_change_target(self):
        plain=encode_soft(two_hot(23.5))
        tagged=with_identity(plain,'candidate/图片|rerender:2')
        self.assertEqual(decode_soft(tagged),decode_soft(plain))
        self.assertEqual(decode_identity(tagged),'candidate/图片|rerender:2')
        self.assertIsNone(decode_identity(plain))
        with self.assertRaises(ValueError):with_identity(tagged,'duplicate')


if __name__ == '__main__':
    unittest.main()

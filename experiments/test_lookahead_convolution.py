import unittest

from lookahead_convolution import FRAMES, WEIGHTS, measure, offline, stream


class LookaheadTests(unittest.TestCase):
    def test_hand_computation_and_release_time(self):
        for run in measure()["runs"]:
            self.assertTrue(run["stream_matches_offline"])
            self.assertEqual(run["last_seen_at_emission"], [2, 3, 4, 5, 6, 6, 6])
        self.assertEqual(offline(FRAMES, WEIGHTS)[0], (5, 0))
        self.assertEqual(offline(FRAMES, WEIGHTS)[-1], (4, 0))

    def test_chunk_boundary_is_not_end_of_speech(self):
        runs = measure()["runs"]
        self.assertGreater(runs[1]["chunk_reset_max_error"], 0)
        self.assertEqual(runs[2]["chunk_reset_max_error"], 0)
        first = list(stream([FRAMES[:3], [], FRAMES[3:]], WEIGHTS))[0]
        self.assertEqual(first, ((5, 0), 2))

    def test_short_utterance_and_zero_lookahead(self):
        self.assertEqual(list(stream([], WEIGHTS)), [])
        self.assertEqual(list(stream([FRAMES[:1]], WEIGHTS)), [((1, 4), 0)])
        self.assertEqual(list(stream([FRAMES[:2]], [(1,), (1,)])),
                         [(FRAMES[0], 0), (FRAMES[1], 1)])

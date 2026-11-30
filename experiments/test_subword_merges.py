import unittest

from subword_merges import encode, learn, measure, merge


class SubwordTests(unittest.TestCase):
    def test_weighted_pairs_and_non_overlapping_merge(self):
        self.assertEqual(learn({"xy": 10, "abc": 1, "abd": 1}, 1), [("x", "y")])
        self.assertEqual(merge(tuple("aaa"), ("a", "a")), ("aa", "a"))

    def test_train_only_rules_and_held_out_inventory(self):
        result = measure()
        self.assertNotIn(result["held_out"], result["train"])
        zero, two, six, full = result["runs"]
        self.assertEqual([len(r["pieces"]) for r in (zero, two, six, full)], [8, 6, 2, 2])
        self.assertEqual(six["pieces"], ("sun", "fish</w>"))
        self.assertEqual(six["absent_from_segmented_train"], [])
        self.assertEqual(full["absent_from_segmented_train"], ["sun"])
        for run in result["runs"]:
            self.assertEqual("".join(run["pieces"]), "sunfish</w>")

    def test_ranked_rules_resolve_competing_pairs(self):
        self.assertEqual(encode("abc", [("b", "c"), ("a", "b")]), ("a", "bc", "</w>"))

from fractions import Fraction as F
import json
from pathlib import Path
import unittest

from draw_window import filters, measure, read, total, write


class DrawWindowTest(unittest.TestCase):
    def test_filter_normalization(self):
        self.assertEqual(filters()[0], [F(16, 25), F(8, 25), F(1, 25)])
        self.assertEqual(filters((1,))[0], [F(1, 4), F(1, 2), F(1, 4)])

    def test_gain_and_axis_order(self):
        fy, fx = filters((1,)), filters()
        impulse = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
        self.assertEqual(read(impulse, fy, fx, 2), [[F(16, 25), F(1, 25)]])
        output = write([[1, 0]], fy, fx, 2)
        self.assertEqual(output[1], [F(4, 25), F(2, 25), F(1, 100)])
        self.assertEqual(total(output), F(1, 2))

    def test_transpose_inner_product(self):
        fy, fx = filters(), filters((0, 1))
        image = [[2, 0, 3], [1, 4, 0], [0, -1, 1]]
        patch = [[1, 3], [-2, 5]]
        def inner(x, y):
            return sum(x[i][j] * y[i][j] for i in range(len(x)) for j in range(len(x[0])))
        self.assertEqual(inner(read(image, fy, fx), patch), inner(image, write(patch, fy, fx)))

    def test_one_hot_control(self):
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        x = [[1, 3, 7], [2, 4, 1], [0, 8, 2]]
        self.assertEqual(write(read(x, identity, identity), identity, identity), x)

    def test_report(self):
        report = measure()
        self.assertTrue(report["passed"])
        self.assertEqual(report["flat_writeback"][0][0], F(289, 625))
        path = Path(__file__).parent / "results" / "draw-window.json"
        self.assertEqual(json.loads(path.read_text()), json.loads(json.dumps(report, default=str)))

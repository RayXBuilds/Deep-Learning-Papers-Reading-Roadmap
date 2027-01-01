import json
from pathlib import Path
import unittest

from dcgan_overlap import measure, scatter


class DcganOverlapTest(unittest.TestCase):
    def test_impulse_alignment(self):
        impulse = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        kernel = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        out = scatter(impulse, kernel)
        self.assertEqual([row[1:4] for row in out[1:4]], kernel)
        self.assertEqual(sum(map(sum, out)), 45)

    def test_separable_coverage_including_edges(self):
        image = [[1] * 5 for _ in range(5)]
        for k, counts in ((3, [1, 2, 1, 2, 1, 2, 1, 2, 1]),
                          (4, [1] + [2] * 8 + [1])):
            expected = [[i * j for j in counts] for i in counts]
            self.assertEqual(scatter(image, [[1] * k for _ in range(k)]), expected)

    def test_adjoint_by_direct_correlation(self):
        x = [[2, -1], [0, 3]]
        kernel = [[4 * i - j for j in range(4)] for i in range(4)]
        y = [[3 * i + j for j in range(4)] for i in range(4)]
        padded = [[0] * 6] + [[0] + row + [0] for row in y] + [[0] * 6]
        def correlate(i, j):
            return sum(padded[2*i+u][2*j+v] * kernel[u][v]
                       for u in range(4) for v in range(4))
        out = scatter(x, kernel)
        lhs = sum(out[i][j] * y[i][j] for i in range(4) for j in range(4))
        rhs = sum(x[i][j] * correlate(i, j) for i in range(2) for j in range(2))
        self.assertEqual(lhs, rhs)

    def test_preserve_parity_group_sum(self):
        kernel = [[1] * 4 for _ in range(4)]
        kernel[1][1], kernel[3][3] = 2, 0
        out = scatter([[1] * 5 for _ in range(5)], kernel)
        self.assertEqual([row[2:6] for row in out[2:6]], [[4] * 4] * 4)
        self.assertEqual(out[0][0], 2)

    def test_report(self):
        result = measure()
        self.assertTrue(result["passed"])
        path = Path(__file__).parent / "results" / "dcgan-overlap.json"
        self.assertEqual(result, json.loads(path.read_text()))

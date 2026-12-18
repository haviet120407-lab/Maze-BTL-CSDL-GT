import random
import unittest
from collections import deque

import maze_solver as ms

SAMPLE = ["S..#", ".#..", "...E"]


def true_shortest(m):
    """Đối chứng độc lập: BFS theo lớp, trả về số bước ngắn nhất hoặc None."""
    dist = {m.start: 0}
    frontier = [m.start]
    while frontier:
        nxt = []
        for r, c in frontier:
            for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                p = (r + dr, c + dc)
                if m.is_open(*p) and p not in dist:
                    dist[p] = dist[(r, c)] + 1
                    nxt.append(p)
        frontier = nxt
    return dist.get(m.end)


class TestParse(unittest.TestCase):
    def setUp(self):
        ms.set_order("RDLU")

    def test_valid(self):
        m = ms.parse_maze(SAMPLE, (3, 4))
        self.assertEqual((m.rows, m.cols, m.start, m.end), (3, 4, (0, 0), (2, 3)))

    def err(self, lines, declared=None):
        with self.assertRaises(ms.MazeError) as cm:
            ms.parse_maze(lines, declared)
        return str(cm.exception)

    def test_missing_start(self):
        self.assertIn("Thiếu điểm xuất phát", self.err(["...#", ".#..", "...E"]))

    def test_missing_end(self):
        self.assertIn("Thiếu điểm đích", self.err(["S..#", ".#..", "...."]))

    def test_two_starts(self):
        self.assertIn("2 điểm xuất phát", self.err(["S..#", ".#S.", "...E"]))

    def test_bad_char(self):
        self.assertIn("Ký tự lạ 'x'", self.err(["S..#", ".x..", "...E"]))

    def test_row_length(self):
        self.assertIn("Hàng 2", self.err(["S..#", ".#.", "...E"]))

    def test_declared_size_mismatch(self):
        self.assertIn("Khai báo 4 hàng", self.err(SAMPLE, (4, 4)))
        self.assertIn("Hàng 1 dài 4", self.err(SAMPLE, (3, 5)))

    def test_empty(self):
        self.err([])


class TestSolve(unittest.TestCase):
    def setUp(self):
        ms.set_order("RDLU")

    def test_sample(self):
        m = ms.parse_maze(SAMPLE, (3, 4))
        r = ms.bfs(m)
        self.assertEqual(r.steps, 5)
        self.assertEqual(ms.directions(r.path), ">>v>v")
        self.assertIsNone(ms.check_path(m, r.path))
        self.assertIsNotNone(ms.dfs(m).path)

    def test_no_exit_is_valid_map(self):
        m = ms.parse_maze(["S#.", "##.", "..E"])
        for fn in ms.ALGOS.values():
            res = fn(m)
            self.assertIsNone(res.path)
            self.assertEqual(res.explored, 1)

    def test_check_path_catches_cheats(self):
        m = ms.parse_maze(SAMPLE, (3, 4))
        self.assertIn("xuyên tường", ms.check_path(m, [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2), (2, 3)]))
        self.assertIn("đi chéo", ms.check_path(m, [(0, 0), (1, 0), (2, 1), (2, 2), (2, 3)]))
        self.assertIn("ngoài bản đồ", ms.check_path(m, [(0, 0), (0, -1)]))
        self.assertIn("không kết thúc", ms.check_path(m, [(0, 0), (0, 1)]))

    def test_random_mazes(self):
        for order in ("RDLU", "ULDR", "LURD"):
            ms.set_order(order)
            for seed in range(70):
                rng = random.Random(seed)
                m = ms.generate(rng.randint(3, 25), rng.randint(3, 25), rng.choice((0.2, 0.3, 0.4)), seed)
                best = true_shortest(m)
                results = {k: fn(m) for k, fn in ms.ALGOS.items()}
                for res in results.values():
                    self.assertIsNone(ms.check_path(m, res.path), (order, seed, res.name))
                self.assertEqual(results["bfs"].steps, best, (order, seed))
                self.assertGreaterEqual(results["dfs"].steps, best)
                self.assertGreaterEqual(results["dfs+"].steps, best)

    def test_random_ends_generator(self):
        for seed in range(40):
            m = ms.generate(12, 15, 0.3, seed, random_ends=True)
            self.assertNotEqual(m.start, m.end)
            self.assertGreaterEqual(abs(m.start[0] - m.end[0]) + abs(m.start[1] - m.end[1]), (12 + 15) // 2)
            self.assertIsNotNone(ms.bfs(m).path)
            self.assertEqual(sum(row.count(ms.START) for row in m.grid), 1)
            self.assertEqual(sum(row.count(ms.END) for row in m.grid), 1)

    def test_shorten_never_longer(self):
        for seed in range(100):
            m = ms.generate(15, 15, 0.25, seed)
            raw = ms.dfs(m)
            short = ms.shorten_path(m, raw.path)
            self.assertLessEqual(len(short), len(raw.path))
            self.assertIsNone(ms.check_path(m, short))


if __name__ == "__main__":
    unittest.main()

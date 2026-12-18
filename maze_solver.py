#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đề tài 02 - Tìm đường đi trong mê cung (BFS, DFS và DFS cải tiến).

Định dạng tệp bản đồ:
    dòng 1 (tùy chọn): "số_hàng số_cột"   ví dụ: 3 4
    các dòng sau     : mỗi dòng một hàng của bản đồ
                       '#' tường, '.' ô trống, 'S' xuất phát (đúng 1), 'E' đích (đúng 1)

Cách dùng:
    python maze_solver.py solve sample.txt                 # chạy cả 3 thuật toán
    python maze_solver.py solve sample.txt --algo bfs      # chỉ BFS (bfs | dfs | dfs+ | all)
    python maze_solver.py solve maze_30x30.txt --visited   # đánh dấu cả các ô đã xét ('+')
    python maze_solver.py solve sample.txt --order DRUL    # đổi thứ tự thử hướng của DFS
    python maze_solver.py gen --size 30 --seed 2 -o maze_30x30.txt
    python maze_solver.py bench maze_10x10.txt maze_30x30.txt maze_50x50.txt

Mã thoát: 0 = thành công (kể cả khi bản đồ hợp lệ nhưng không có lối ra),
          2 = dữ liệu bản đồ sai, 1 = có thuật toán trả về đường đi không hợp lệ.
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

WALL, FREE, START, END = "#", ".", "S", "E"
VALID_CHARS = {WALL, FREE, START, END}

# Bốn hướng đi: (d_hàng, d_cột, ký hiệu). Chỉ đi lên/xuống/trái/phải, không đi chéo.
_DIR_TABLE = {"R": (0, 1, ">"), "D": (1, 0, "v"), "L": (0, -1, "<"), "U": (-1, 0, "^")}
DIRS = [_DIR_TABLE[k] for k in "RDLU"]  # mặc định: phải, xuống, trái, lên
_ARROW = {(dr, dc): sym for dr, dc, sym in _DIR_TABLE.values()}


def set_order(order: str) -> None:
    """Đặt thứ tự thử hướng, ví dụ 'RDLU' (R phải, D xuống, L trái, U lên)."""
    global DIRS
    order = order.upper()
    if sorted(order) != sorted("RDLU"):
        raise ValueError("--order phải là một hoán vị của R, D, L, U (ví dụ RDLU)")
    DIRS = [_DIR_TABLE[k] for k in order]


# --------------------------------------------------------------------------
# a) Biểu diễn mê cung
# --------------------------------------------------------------------------
class MazeError(Exception):
    """Dữ liệu bản đồ sai định dạng."""


@dataclass
class Maze:
    rows: int
    cols: int
    grid: list
    start: tuple
    end: tuple

    def is_open(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] != WALL

    def neighbors(self, cell):
        r, c = cell
        for dr, dc, _ in DIRS:
            if self.is_open(r + dr, c + dc):
                yield (r + dr, c + dc)


def parse_maze(lines, declared=None) -> Maze:
    """Kiểm tra và dựng Maze từ các dòng văn bản. Gom toàn bộ lỗi rồi báo một lần."""
    rows_text = [ln.rstrip() for ln in lines]
    if not rows_text:
        raise MazeError("Bản đồ rỗng.")
    errors = []
    if declared:
        rows, cols = declared
        if rows <= 0 or cols <= 0:
            raise MazeError(f"Kích thước khai báo không hợp lệ: {rows} x {cols}.")
        if len(rows_text) != rows:
            errors.append(f"Khai báo {rows} hàng nhưng bản đồ có {len(rows_text)} hàng.")
    else:
        rows, cols = len(rows_text), len(rows_text[0])

    starts, ends = [], []
    for r, text in enumerate(rows_text):
        if len(text) != cols:
            errors.append(f"Hàng {r + 1} dài {len(text)} ký tự, cần {cols}.")
        for c, ch in enumerate(text):
            if ch not in VALID_CHARS:
                errors.append(f"Ký tự lạ {ch!r} tại hàng {r + 1}, cột {c + 1}.")
            elif ch == START:
                starts.append((r, c))
            elif ch == END:
                ends.append((r, c))
    if not starts:
        errors.append("Thiếu điểm xuất phát S.")
    elif len(starts) > 1:
        errors.append(f"Có {len(starts)} điểm xuất phát S, chỉ được phép một.")
    if not ends:
        errors.append("Thiếu điểm đích E.")
    elif len(ends) > 1:
        errors.append(f"Có {len(ends)} điểm đích E, chỉ được phép một.")

    if errors:
        if len(errors) > 10:
            errors = errors[:10] + [f"... và {len(errors) - 10} lỗi khác."]
        raise MazeError("\n".join(errors))
    return Maze(rows, cols, [list(t) for t in rows_text], starts[0], ends[0])


def load_maze(path: str) -> Maze:
    try:
        with open(path, encoding="utf-8") as f:
            lines = [ln.rstrip("\r\n") for ln in f]
    except OSError as e:
        raise MazeError(f"Không đọc được tệp: {e}")
    while lines and not lines[-1].strip():  # bỏ dòng trống ở cuối tệp
        lines.pop()
    if not lines:
        raise MazeError("Tệp rỗng.")
    declared = None
    head = lines[0].split()
    if len(head) == 2 and all(t.isdigit() for t in head):  # dòng khai báo kích thước
        declared = (int(head[0]), int(head[1]))
        lines = lines[1:]
    return parse_maze(lines, declared)


# --------------------------------------------------------------------------
# b) Tìm đường: BFS, DFS, DFS cải tiến
# --------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    path: Optional[list]
    visited: set
    seconds: float

    @property
    def steps(self) -> Optional[int]:
        return None if self.path is None else len(self.path) - 1

    @property
    def explored(self) -> int:
        """Số ô đã xét = số ô đã được đánh dấu 'đã thăm' khi thuật toán dừng."""
        return len(self.visited)


def bfs(m: Maze) -> Result:
    """Tìm kiếm theo chiều rộng: luôn cho đường ngắn nhất (tính theo số bước)."""
    t0 = time.perf_counter()
    parent = {m.start: None}
    queue = deque([m.start])
    reached = False
    while queue and not reached:
        cur = queue.popleft()
        for nxt in m.neighbors(cur):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == m.end:
                reached = True
                break
            queue.append(nxt)
    path = None
    if reached:
        path, cell = [], m.end
        while cell is not None:
            path.append(cell)
            cell = parent[cell]
        path.reverse()
    return Result("BFS", path, set(parent), time.perf_counter() - t0)


def dfs(m: Maze, heuristic: bool = False, shorten: bool = False, name: str = "DFS") -> Result:
    """Tìm kiếm theo chiều sâu (dùng ngăn xếp tường minh, không đệ quy).

    Đường đi chính là nội dung ngăn xếp khi chạm E; mỗi ô chỉ được thăm một lần
    nên chương trình không bao giờ lặp vô hạn.
    """
    t0 = time.perf_counter()
    end = m.end

    def candidates(cell):
        nbrs = list(m.neighbors(cell))
        if heuristic:  # thử ô gần đích (khoảng cách Manhattan) trước; sort ổn định
            nbrs.sort(key=lambda p: abs(p[0] - end[0]) + abs(p[1] - end[1]))
        return iter(nbrs)

    visited = {m.start}
    stack = [m.start]
    iters = [candidates(m.start)]
    path = None
    while stack:
        if stack[-1] == end:
            path = list(stack)
            break
        for nxt in iters[-1]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
                iters.append(candidates(nxt))
                break
        else:  # hết hướng đi: lùi lại
            stack.pop()
            iters.pop()
    if path and shorten:
        path = shorten_path(m, path)
    return Result(name, path, visited, time.perf_counter() - t0)


def shorten_path(m: Maze, path: list) -> list:
    """Cắt các đoạn đi vòng: từ mỗi ô nhảy thẳng tới ô xa nhất phía sau mà nó kề sát."""
    index = {cell: i for i, cell in enumerate(path)}
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = max(index[n] for n in m.neighbors(path[i]) if index.get(n, -1) > i)
        out.append(path[j])
        i = j
    return out


def dfs_improved(m: Maze) -> Result:
    """DFS cải tiến = (1) ưu tiên hướng về phía đích + (2) cắt đoạn đi vòng sau khi tìm xong."""
    return dfs(m, heuristic=True, shorten=True, name="DFS cải tiến")


ALGOS = {"bfs": bfs, "dfs": dfs, "dfs+": dfs_improved}


# --------------------------------------------------------------------------
# Kiểm tra và hiển thị
# --------------------------------------------------------------------------
def check_path(m: Maze, path) -> Optional[str]:
    """Kiểm tra từng bước. Trả về None nếu hợp lệ, ngược lại là mô tả lỗi."""
    if not path:
        return "đường đi rỗng"
    if path[0] != m.start:
        return "không bắt đầu tại S"
    for k, (r, c) in enumerate(path):
        if not (0 <= r < m.rows and 0 <= c < m.cols):
            return f"bước {k}: ra ngoài bản đồ tại ({r},{c})"
        if m.grid[r][c] == WALL:
            return f"bước {k}: đi xuyên tường tại ({r},{c})"
        if k and abs(r - path[k - 1][0]) + abs(c - path[k - 1][1]) != 1:
            return f"bước {k}: nhảy cóc hoặc đi chéo tới ({r},{c})"
    if path[-1] != m.end:
        return "không kết thúc tại E"
    if len(set(path)) != len(path):
        return "đường đi lặp lại ô"
    return None


def directions(path) -> str:
    return "".join(_ARROW[(b[0] - a[0], b[1] - a[1])] for a, b in zip(path, path[1:]))


def render(m: Maze, path=None, visited=None) -> str:
    """Vẽ bản đồ: '*' là đường đi, '+' là ô đã xét (tùy chọn); S, E, '#' giữ nguyên."""
    on_path = set(path or [])
    out = []
    for r in range(m.rows):
        row = []
        for c in range(m.cols):
            ch = m.grid[r][c]
            if ch == FREE:
                if (r, c) in on_path:
                    ch = "*"
                elif visited and (r, c) in visited:
                    ch = "+"
            row.append(ch)
        out.append("".join(row))
    return "\n".join(out)


def print_result(m: Maze, res: Result, show_visited: bool, coords: bool) -> None:
    print(f"=== {res.name} ===")
    if res.path is None:
        print("Không có đường đi từ S đến E (bản đồ hợp lệ nhưng không có lối ra).")
    else:
        print(f"Tìm thấy đường đi: {res.steps} bước ({len(res.path)} ô, tính cả S và E)")
        print(f"Hướng đi: {directions(res.path)}")
        if coords:
            print("Tọa độ (hàng, cột; đếm từ 0): " + " -> ".join(f"({r},{c})" for r, c in res.path))
    print(f"Số ô đã xét: {res.explored}")
    print(f"Thời gian: {res.seconds * 1000:.3f} ms")
    print(render(m, res.path, res.visited if show_visited else None))
    print()


# --------------------------------------------------------------------------
# Sinh bản đồ và đánh giá
# --------------------------------------------------------------------------
def generate(rows: int, cols: int, density: float, seed: int, random_ends: bool = False) -> Maze:
    """Bản đồ ngẫu nhiên có nhiều ngã rẽ và luôn có lối ra.

    Mặc định S ở góc trên trái, E ở góc dưới phải. Với random_ends=True, S và E nằm ở hai ô
    trống ngẫu nhiên cách nhau (theo khoảng cách Manhattan) ít nhất (rows + cols) // 2.
    """
    rng = random.Random(seed)
    while True:
        grid = [[WALL if rng.random() < density else FREE for _ in range(cols)] for _ in range(rows)]
        if random_ends:
            cells = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == FREE]
            if len(cells) < 2:
                continue
            s, e = rng.sample(cells, 2)
            if abs(s[0] - e[0]) + abs(s[1] - e[1]) < (rows + cols) // 2:
                continue
        else:
            s, e = (0, 0), (rows - 1, cols - 1)
        grid[s[0]][s[1]], grid[e[0]][e[1]] = START, END
        m = Maze(rows, cols, grid, s, e)
        if bfs(m).path:
            return m


def cmd_solve(args) -> int:
    try:
        set_order(args.order)
        m = load_maze(args.file)
    except (MazeError, ValueError) as e:
        print(f"Lỗi dữ liệu: {e}", file=sys.stderr)
        return 2
    print(f"Mê cung {m.rows} x {m.cols}, S = {m.start}, E = {m.end}")
    print(render(m))
    print()
    keys = list(ALGOS) if args.algo == "all" else [args.algo]
    status = 0
    for key in keys:
        res = ALGOS[key](m)
        if res.path is not None:
            err = check_path(m, res.path)
            if err:
                print(f"!!! {res.name} trả về đường KHÔNG hợp lệ: {err}", file=sys.stderr)
                status = 1
                continue
        print_result(m, res, args.visited, args.coords)
    return status


def cmd_gen(args) -> int:
    rows, cols = (args.size, args.size) if args.size else (args.rows, args.cols)
    m = generate(rows, cols, args.density, args.seed, args.random_ends)
    text = f"{m.rows} {m.cols}\n" + "\n".join("".join(r) for r in m.grid) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Đã ghi {args.output} ({rows} x {cols}, mật độ tường {args.density}, seed {args.seed})")
    else:
        print(text, end="")
    return 0


def cmd_bench(args) -> int:
    try:
        set_order(args.order)
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 2
    print(f"Thứ tự thử hướng: {''.join(d[2] for d in DIRS)}  |  thời gian = trung vị của {args.repeat} lần chạy\n")
    print("| Bản đồ | Thuật toán | Độ dài đường (bước) | Số ô đã xét | Thời gian (ms) |")
    print("|---|---|---:|---:|---:|")
    status = 0
    for path in args.files:
        try:
            m = load_maze(path)
        except MazeError as e:
            print(f"Lỗi dữ liệu ở {path}: {e}", file=sys.stderr)
            return 2
        label = f"{m.rows}x{m.cols}"
        for key, fn in ALGOS.items():
            runs = [fn(m) for _ in range(args.repeat)]
            res = runs[0]
            if res.path is not None and check_path(m, res.path):
                print(f"!!! {res.name} trên {path}: đường không hợp lệ ({check_path(m, res.path)})", file=sys.stderr)
                status = 1
            ms = statistics.median(r.seconds for r in runs) * 1000
            steps = "—" if res.steps is None else str(res.steps)
            print(f"| {label} | {res.name} | {steps} | {res.explored} | {ms:.3f} |")
    return status


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # để tiếng Việt hiển thị đúng trên Windows
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Tìm đường đi trong mê cung (BFS / DFS / DFS cải tiến)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("solve", help="giải một bản đồ")
    ps.add_argument("file")
    ps.add_argument("--algo", choices=["bfs", "dfs", "dfs+", "all"], default="all")
    ps.add_argument("--visited", action="store_true", help="đánh dấu các ô đã xét bằng '+'")
    ps.add_argument("--coords", action="store_true", help="in danh sách tọa độ của đường đi")
    ps.add_argument("--order", default="RDLU", help="thứ tự thử hướng: R phải, D xuống, L trái, U lên")
    ps.set_defaults(func=cmd_solve)

    pg = sub.add_parser("gen", help="sinh bản đồ ngẫu nhiên có lối ra")
    pg.add_argument("--size", type=int, help="bản đồ vuông size x size")
    pg.add_argument("--rows", type=int, default=10)
    pg.add_argument("--cols", type=int, default=10)
    pg.add_argument("--density", type=float, default=0.3, help="tỉ lệ ô tường (mặc định 0.3)")
    pg.add_argument("--seed", type=int, default=1)
    pg.add_argument("--random-ends", action="store_true", help="đặt S và E ở vị trí ngẫu nhiên thay vì hai góc")
    pg.add_argument("-o", "--output")
    pg.set_defaults(func=cmd_gen)

    pb = sub.add_parser("bench", help="so sánh các thuật toán trên nhiều bản đồ")
    pb.add_argument("files", nargs="+")
    pb.add_argument("--repeat", type=int, default=20)
    pb.add_argument("--order", default="RDLU")
    pb.set_defaults(func=cmd_bench)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

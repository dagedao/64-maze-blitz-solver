"""64-Maze Blitz: fastest Python maze solver.

For each maze in the batch, print the fewest 4-directional steps from
'S' to 'E', or -1 when 'E' is unreachable.

Algorithm (adaptive bidirectional BFS)
-------------------------------------
The search runs from both ends at once over a flat grid padded with a
wall border, always expanding the smaller frontier one whole level at
a time.  Visited cells are marked in the grid itself (1 = reached from
'S', 2 = reached from 'E'), so a neighbour test is a single byte
lookup.  When a frontier is a single cell the search walks the
corridor directly instead of allocating a new frontier list per step,
which keeps serpentine and perfect mazes (frontier ~1) cheap.

When both frontiers grow large the maze is open, and per-cell work in
Python becomes the bottleneck.  The search then switches to a
bit-parallel form: the whole grid is one big integer, one bit per
cell, and a BFS level is four shifts and a mask, all in C.  Levels are
expanded in small chunks between contact checks; the chunk size is
bounded by the Manhattan lower bound so a chunk never runs far past
the meeting point.  The first level that generates a cell already
reached from the other end gives the exact distance: that cell lies
on the boundary of the other search's visited ball, so the total is
this level's distance plus the other side's radius.

Input is read from the single file in /input and answers are written
to the matching file in /output, as the brief requires.  When /input
holds no file (the listing's free-sample check), standard input and
output are used instead.
"""

import os
import sys

# Translation tables mapping grid bytes to ASCII '0'/'1' so that
# int(translated, 2) builds a bitmask with one bit per cell.
_OPEN_TABLE = bytes(49 if b in (46, 1, 2) else 48 for b in range(256))
_FROM_S_TABLE = bytes(49 if b == 1 else 48 for b in range(256))
_FROM_E_TABLE = bytes(49 if b == 2 else 48 for b in range(256))

# Switch to the bit-parallel search once both frontiers reach this
# size: below it, per-cell expansion is cheaper than big-integer
# shifts over the whole grid; above it, the shifts win by a wide
# margin.  Corridor mazes never reach it on both sides at once.
_SWITCH_FRONTIER = 11


def solve(rows_count, cols_count, rows):
    """Fewest steps from S to E in one maze, or -1 if unreachable."""
    width = cols_count + 2
    wall_row = b"#" * width
    # Padded flat grid: wall border on every side, so neighbour
    # offsets (+1, -1, +width, -width) never wrap or leave the grid.
    grid = bytearray(wall_row + b"#" + b"##".join(rows) + b"#" + wall_row)
    start = grid.find(83)  # 'S'
    exit_ = grid.find(69)  # 'E'
    grid[start] = 1
    grid[exit_] = 2
    frontier_s = [start]
    frontier_e = [exit_]
    dist_s = 0
    dist_e = 0

    while frontier_s and frontier_e:
        if (len(frontier_s) >= _SWITCH_FRONTIER
                and len(frontier_e) >= _SWITCH_FRONTIER):
            break
        if len(frontier_s) <= len(frontier_e):
            if len(frontier_s) == 1:
                # Walk a corridor: follow the unique open neighbour
                # until a branch, a dead end, or the other search.
                pos = frontier_s[0]
                while True:
                    count = 0
                    nxt = 0
                    nb = pos + 1
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 2:
                        return dist_s + 1 + dist_e
                    nb = pos - 1
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 2:
                        return dist_s + 1 + dist_e
                    nb = pos + width
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 2:
                        return dist_s + 1 + dist_e
                    nb = pos - width
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 2:
                        return dist_s + 1 + dist_e
                    if count == 1:
                        dist_s += 1
                        grid[nxt] = 1
                        pos = nxt
                        continue
                    if count == 0:
                        frontier_s = []
                        break
                    dist_s += 1
                    frontier_s = []
                    for nb in (pos + 1, pos - 1, pos + width, pos - width):
                        if grid[nb] == 46:
                            grid[nb] = 1
                            frontier_s.append(nb)
                    break
                continue
            dist_s += 1
            new_frontier = []
            append = new_frontier.append
            for pos in frontier_s:
                nb = pos + 1
                val = grid[nb]
                if val == 46:
                    grid[nb] = 1
                    append(nb)
                elif val == 2:
                    return dist_s + dist_e
                nb = pos - 1
                val = grid[nb]
                if val == 46:
                    grid[nb] = 1
                    append(nb)
                elif val == 2:
                    return dist_s + dist_e
                nb = pos + width
                val = grid[nb]
                if val == 46:
                    grid[nb] = 1
                    append(nb)
                elif val == 2:
                    return dist_s + dist_e
                nb = pos - width
                val = grid[nb]
                if val == 46:
                    grid[nb] = 1
                    append(nb)
                elif val == 2:
                    return dist_s + dist_e
            frontier_s = new_frontier
        else:
            if len(frontier_e) == 1:
                pos = frontier_e[0]
                while True:
                    count = 0
                    nxt = 0
                    nb = pos + 1
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 1:
                        return dist_s + dist_e + 1
                    nb = pos - 1
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 1:
                        return dist_s + dist_e + 1
                    nb = pos + width
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 1:
                        return dist_s + dist_e + 1
                    nb = pos - width
                    val = grid[nb]
                    if val == 46:
                        count += 1
                        nxt = nb
                    elif val == 1:
                        return dist_s + dist_e + 1
                    if count == 1:
                        dist_e += 1
                        grid[nxt] = 2
                        pos = nxt
                        continue
                    if count == 0:
                        frontier_e = []
                        break
                    dist_e += 1
                    frontier_e = []
                    for nb in (pos + 1, pos - 1, pos + width, pos - width):
                        if grid[nb] == 46:
                            grid[nb] = 2
                            frontier_e.append(nb)
                    break
                continue
            dist_e += 1
            new_frontier = []
            append = new_frontier.append
            for pos in frontier_e:
                nb = pos + 1
                val = grid[nb]
                if val == 46:
                    grid[nb] = 2
                    append(nb)
                elif val == 1:
                    return dist_s + dist_e
                nb = pos - 1
                val = grid[nb]
                if val == 46:
                    grid[nb] = 2
                    append(nb)
                elif val == 1:
                    return dist_s + dist_e
                nb = pos + width
                val = grid[nb]
                if val == 46:
                    grid[nb] = 2
                    append(nb)
                elif val == 1:
                    return dist_s + dist_e
                nb = pos - width
                val = grid[nb]
                if val == 46:
                    grid[nb] = 2
                    append(nb)
                elif val == 1:
                    return dist_s + dist_e
            frontier_e = new_frontier
    else:
        return -1
    if not frontier_s or not frontier_e:
        return -1

    # Bit-parallel phase.  One bit per padded cell; the first grid
    # byte is the most significant bit, so neighbours are shifts by
    # 1 (left/right) and by width (up/down).  The wall border keeps
    # horizontal shifts from wrapping into the next row.
    open_mask = int(grid.translate(_OPEN_TABLE), 2)
    visited_s = int(grid.translate(_FROM_S_TABLE), 2)
    visited_e = int(grid.translate(_FROM_E_TABLE), 2)
    remaining_s = open_mask ^ visited_s
    remaining_e = open_mask ^ visited_e
    # Frontier cells are the visited cells next to a cell this side
    # has not reached yet.
    front_s = visited_s & ((remaining_s << 1) | (remaining_s >> 1)
                           | (remaining_s << width)
                           | (remaining_s >> width))
    front_e = visited_e & ((remaining_e << 1) | (remaining_e >> 1)
                           | (remaining_e << width)
                           | (remaining_e >> width))
    start_row, start_col = divmod(start, width)
    exit_row, exit_col = divmod(exit_, width)
    manhattan = abs(start_row - exit_row) + abs(start_col - exit_col)

    while True:
        # Expand the S side in a chunk, then check for contact:
        # contact happened exactly when some E-visited bit has been
        # removed from remaining_s.  The stored levels then give the
        # first contacting level, hence the exact distance.
        gap = manhattan - dist_s - dist_e
        chunk = 8 if gap > 16 else (gap // 2 if gap > 2 else 1)
        levels = []
        for _ in range(chunk):
            new_level = ((front_s << 1) | (front_s >> 1)
                         | (front_s << width)
                         | (front_s >> width)) & remaining_s
            if not new_level:
                break
            remaining_s ^= new_level
            front_s = new_level
            levels.append(new_level)
        if remaining_s & visited_e != visited_e:
            for offset, level in enumerate(levels):
                if level & visited_e:
                    return dist_s + offset + 1 + dist_e
        if len(levels) < chunk:
            return -1
        dist_s += chunk
        visited_s = open_mask ^ remaining_s

        gap = manhattan - dist_s - dist_e
        chunk = 8 if gap > 16 else (gap // 2 if gap > 2 else 1)
        levels = []
        for _ in range(chunk):
            new_level = ((front_e << 1) | (front_e >> 1)
                         | (front_e << width)
                         | (front_e >> width)) & remaining_e
            if not new_level:
                break
            remaining_e ^= new_level
            front_e = new_level
            levels.append(new_level)
        if remaining_e & visited_s != visited_s:
            for offset, level in enumerate(levels):
                if level & visited_s:
                    return dist_s + dist_e + offset + 1
        if len(levels) < chunk:
            return -1
        dist_e += chunk
        visited_e = open_mask ^ remaining_e


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        # The brief puts exactly one <id>.in file in /input; prefer a
        # .in name if anything else ever shares the directory.
        name = next((n for n in names if n.endswith(".in")), names[0])
        with open("/input/" + name, "rb") as handle:
            data = handle.read()
    else:
        name = None
        data = sys.stdin.buffer.read()

    tokens = data.split()
    answers = []
    if tokens:
        index = 1
        for _ in range(int(tokens[0])):
            rows_count = int(tokens[index])
            cols_count = int(tokens[index + 1])
            rows = tokens[index + 2:index + 2 + rows_count]
            index += 2 + rows_count
            answers.append(str(solve(rows_count, cols_count, rows)))
    output = ("\n".join(answers) + "\n").encode() if answers else b""

    if name is not None:
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "wb") as handle:
            handle.write(output)
    else:
        sys.stdout.buffer.write(output)


if __name__ == "__main__":
    main()

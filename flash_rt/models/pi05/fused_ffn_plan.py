"""Which block multiplies what when both products of the language model's FFN are one launch.

The kernels ``prefix_ffn_*`` take 170 blocks, one per multiprocessor. The first
product has 1024 groups of 32 columns and 16 stages of K, the second 64 groups
and 128 stages, and a stage of the second needs what 16 stages of the first
make: a *cell*, one band of rows by eight groups of columns.

A block makes some cells one after the other and then takes stages of the
second product for one band of rows and one strip of eight groups, sharing its K
with the other blocks of that band and strip. Two things have to come out right:
all blocks finish at the same time, and a stage's cell is there by the time the
stage is due, so that nobody waits. The first is a matter of how many cells and
stages each block gets, the second of the order of the stages. Both depend on
the number of rows only, so they are worked out here, once per prompt length.
"""

from __future__ import annotations

from typing import NamedTuple

BLOCKS, STRIPS, STAGES = 170, 8, 128  # strips of columns and stages of K of the second product; its stages are the cells of a band
CELL = 16  # stages of the first product in a cell
CELL_END = 1.25  # what activating, quantizing and storing a cell takes, in stages
AHEAD = 3  # stages a block has on their way at a time: it sends for its first ones while it is at its last cell
ROW, STAGES_AT, ROUNDS = 96, 16, 5  # words of a block, where its stages begin, and how many cells it can make


class Shape(NamedTuple):
    """How a kernel cuts the second product: rows into ``bands`` of ``tiles``
    tiles, K among ``parts`` blocks."""
    tiles: int
    bands: int
    parts: int


SHAPES = (Shape(11, 3, 7), Shape(12, 3, 7), Shape(10, 4, 5), Shape(11, 4, 5), Shape(12, 4, 5))


def shape_for(all_tiles: int) -> Shape:
    return next(s for s in SHAPES if s.tiles * s.bands >= all_tiles)


def _cells_per_block(shape: Shape) -> list:
    cells, takers = STAGES * shape.bands, STRIPS * shape.bands * shape.parts
    cost = CELL + CELL_END
    level = (cells * cost + STRIPS * shape.bands * STAGES) / BLOCKS
    # A block without a share of the second product makes as many as fit the time
    count, left = [0] * BLOCKS, cells
    for block in range(takers, BLOCKS):
        count[block] = min(int(level // cost), left)
        left -= count[block]
    # The rest evenly; one more for the later parts, which finish fewer tiles
    every, more = divmod(left, takers)
    ordered = sorted(range(takers), key=lambda block: (-(block % shape.parts), block // shape.parts))
    for i, block in enumerate(ordered):
        count[block] = every + (i < more)
    return count


def _shares(shape: Shape, cells: list, round_of: list) -> list:
    """The stages of K of every part of one band and strip, in the order it takes them."""
    cost = CELL + CELL_END
    busy = [n * cost for n in cells]
    level = (STAGES + sum(busy)) / shape.parts
    count = [max(0, int(level - b)) for b in busy]
    parts = range(shape.parts)
    while sum(count) < STAGES:
        count[min(parts, key=lambda p: busy[p] + count[p])] += 1
    while sum(count) > STAGES:
        count[max(parts, key=lambda p: busy[p] + count[p])] -= 1
    # The cells that are there first go to the stages that are due first
    due = sorted((busy[p] + i - (cost if i < AHEAD else 0), p, i) for p in parts for i in range(count[p]))
    shares = [[0] * n for n in count]
    for (_, p, i), k in zip(due, sorted(range(STAGES), key=lambda k: (round_of[k], k))):
        shares[p][i] = k
    return shares


def plan(all_tiles: int) -> list:
    """``BLOCKS`` rows of ``ROW`` words, as the kernels read them.

    Word 0: cells | stages << 8 | part << 16 | band << 20 | strip << 24. Words
    1 to 5, a cell: K of the second product it becomes | band << 8 | round <<
    12, the round being how many the block has made before it. Words 6 to 10:
    how many cells the block's band gets in each round, which is what a stage
    waits for. From word 16 on, a stage: where its operand is, in tiles of 128
    columns | where its weights are, in eight groups << 13 | the round to wait
    for, plus one << 24 | whether it is of the second product << 27 | band << 28.
    """
    shape = shape_for(all_tiles)
    tiles, bands, parts = shape
    per_block = _cells_per_block(shape)

    # Round by round, so that blocks side by side read the same weights at the same time
    cells, rounds = [[] for _ in range(BLOCKS)], [[0] * STAGES for _ in range(bands)]
    order = [(r, block) for r in range(max(per_block)) for block in range(BLOCKS) if per_block[block] > r]
    for at, (r, block) in enumerate(order):
        k, band = divmod(at, bands)
        cells[block].append((k, band, r))
        rounds[band][k] = r

    words = []
    shares = {}
    for block in range(BLOCKS):
        row = [0] * STAGES_AT
        row[0] = len(cells[block])
        stages = []
        for i, (k, band, r) in enumerate(cells[block]):
            row[1 + i] = k | band << 8 | r << 12
            stages += [(j * all_tiles + band * tiles) | (j * STAGES + k) << 13 | band << 28 for j in range(CELL)]
        if block < STRIPS * bands * parts:
            team, part = divmod(block, parts)
            strip, band = divmod(team, bands)
            if part == 0:
                shares[team] = _shares(shape, per_block[block:block + parts], rounds[band])
            share, waited = shares[team][part], set()
            if any(rounds[band][k] >= per_block[block] - 1 for k in share[:AHEAD]):
                raise AssertionError("a block would wait for a cell while its own last one is not made")
            row[0] |= len(share) << 8 | part << 16 | band << 20 | strip << 24
            row[6:6 + ROUNDS] = [rounds[band].count(r) for r in range(ROUNDS)]
            for k in share:
                r = rounds[band][k]
                wait = 0 if r in waited else r + 1  # once for each round: one may be there before the one in front of it
                waited.add(r)
                stages.append((k * all_tiles + band * tiles) | (k * STRIPS + strip) << 13 | wait << 24 | 1 << 27 | band << 28)
        words += row + stages + [0] * (ROW - STAGES_AT - len(stages))
    return words

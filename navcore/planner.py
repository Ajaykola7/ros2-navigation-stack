"""Distance to the goal from everywhere, around all known obstacles.

One Dijkstra search outward from the goal gives every cell its remaining cost.
Following it downhill gives the path, and the controller can ask for the value
at any point it might drive to.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from .gridmap import GridMap
from .simulator import ROBOT_RADIUS


class GoalField:
    def __init__(self, grid: GridMap, goal, radius=ROBOT_RADIUS, comfort=0.35, weight=3.0):
        """Cells closer to an obstacle than `radius` are closed; up to `comfort` beyond that they cost extra."""
        self.grid, self.goal = grid, np.asarray(goal, float)[:2]
        distance = grid.distance
        open_ = (distance > radius + 0.5 * grid.resolution) & grid.known
        row, column = grid.cell(self.goal)
        if not grid.inside(row, column):
            raise ValueError("the goal is off the map")
        self.cost = np.full(grid.shape, np.inf)
        self.reachable = bool(open_[row, column])
        if not self.reachable:
            return
        price = 1 + weight * np.clip((radius + comfort - distance) / comfort, 0, 1) ** 2
        number = np.full(grid.shape, -1)
        number[open_] = np.arange(open_.sum())
        rows, columns, values = [], [], []
        h, w = grid.shape
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = (slice(0, h - dr), slice(max(0, -dc), w - max(0, dc)))
            b = (slice(dr, h), slice(max(0, dc), w - max(0, -dc)))
            ok = open_[a] & open_[b]
            if dr and dc:                                          # do not cut across the corner of a closed cell
                ok &= open_[a[0], b[1]] & open_[b[0], a[1]]
            rows.append(number[a][ok])
            columns.append(number[b][ok])
            values.append(0.5 * (price[a][ok] + price[b][ok]) * np.hypot(dr, dc) * grid.resolution)
        n = int(open_.sum())
        graph = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (n, n))
        self.cost[open_] = dijkstra(graph, directed=False, indices=number[row, column])

    def at(self, points, outside=1e3):
        """Remaining cost at world points; `outside` where the goal cannot be reached from."""
        value = self.grid.look_up(self.cost, points, outside)
        return np.where(np.isfinite(value), value, outside)

    def path(self, start, limit=5000):
        """Points from start to goal, or None if there is no way."""
        row, column = self.grid.cell(np.asarray(start, float)[:2])
        if not self.grid.inside(row, column):
            return None
        if not np.isfinite(self.cost[row, column]):                # slightly inside the closed zone: step out of it first
            r0, c0 = max(row - 6, 0), max(column - 6, 0)
            patch = self.cost[r0:row + 7, c0:column + 7]
            if not np.isfinite(patch).any():
                return None
            rows, columns = np.nonzero(np.isfinite(patch))
            nearest = np.hypot(rows + r0 - row, columns + c0 - column).argmin()
            row, column = rows[nearest] + r0, columns[nearest] + c0
        cells = [(int(row), int(column))]
        while self.cost[cells[-1]] > 0 and len(cells) < limit:
            r, c = cells[-1]
            r0, c0 = max(r - 1, 0), max(c - 1, 0)
            patch = self.cost[r0:r + 2, c0:c + 2]
            away = np.hypot(np.arange(r0, r0 + patch.shape[0])[:, None] - r, np.arange(c0, c0 + patch.shape[1])[None] - c)
            with np.errstate(invalid="ignore", divide="ignore"):
                slope = np.where(away > 0, (self.cost[r, c] - patch) / away, -np.inf)
            best = np.unravel_index(slope.argmax(), slope.shape)
            if slope[best] <= 0:
                break
            cells.append((int(best[0] + r0), int(best[1] + c0)))
        cells = np.array(cells)
        path = self.grid.center(cells[:, 0], cells[:, 1])
        path[-1] = self.goal if self.cost[tuple(cells[-1])] == 0 else path[-1]
        return path

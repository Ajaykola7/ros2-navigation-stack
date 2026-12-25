"""What is around the robot that is not on the map: things that stand still, and people who walk."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import wrap
from .gridmap import GridMap


class ObstacleLayer:
    """The map plus whatever the laser has seen since. Beams add obstacles where they end and clear them where they pass."""

    def __init__(self, grid: GridMap):
        self.grid = grid
        self.seen = np.zeros(grid.shape, np.int8)                  # evidence for an obstacle, 0 to 10

    def update(self, pose, scan):
        angle = pose[2] + scan.angles
        direction = np.column_stack([np.cos(angle), np.sin(angle)])
        step = np.arange(0.0, scan.max_range, self.grid.resolution)
        along = pose[:2] + direction[:, None] * step[None, :, None]
        passed = step[None] < (scan.ranges[:, None] - 2 * self.grid.resolution)
        row, column = self.grid.cell(along[passed])
        ok = self.grid.inside(row, column)
        free = np.zeros(self.grid.shape, bool)
        free[row[ok], column[ok]] = True
        self.seen[free] = np.maximum(self.seen[free] - 2, 0)
        hit = scan.ranges < scan.max_range - 1e-6
        row, column = self.grid.cell(pose[:2] + direction[hit] * scan.ranges[hit, None])
        ok = self.grid.inside(row, column)
        marks = np.zeros(self.grid.shape, bool)
        marks[row[ok], column[ok]] = True
        self.seen[marks] = np.minimum(self.seen[marks] + 3, 10)

    def remove(self, points, radius):
        """Forget evidence around these points. Used for people, who are handled by the tracker."""
        for x, y in points:
            (r0, r1), (c0, c1) = self.grid.cell(np.array([[x - radius, y - radius], [x + radius, y + radius]]))
            self.seen[max(r0, 0):max(r1 + 1, 0), max(c0, 0):max(c1 + 1, 0)] = 0

    def combined(self):
        return GridMap(self.grid.occupied | (self.seen >= 5), self.grid.resolution, self.grid.origin, self.grid.known)


@dataclass
class Track:
    state: np.ndarray                                              # x, y, vx, vy
    cov: np.ndarray
    start: np.ndarray                                              # where it was first seen
    age: int = 1
    missed: int = 0
    walks: bool = False                                            # has really moved, so it is a person and not a box


class PeopleTracker:
    """Groups beams that hit something new, and follows each group with a constant-velocity Kalman filter."""

    def __init__(self, grid: GridMap, dt=0.1, body_radius=0.25):
        self.grid, self.dt, self.body_radius = grid, dt, body_radius
        self.tracks: list[Track] = []
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        g = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * 1.5 ** 2                                # people change speed by about 1.5 m/s^2
        self.R = np.eye(2) * 0.06 ** 2

    def detections(self, pose, scan):
        """Centres of person-sized groups of neighbouring beams that the map does not explain."""
        hit = scan.ranges < scan.max_range - 1e-6
        angle = pose[2] + scan.angles
        ends = pose[:2] + np.column_stack([np.cos(angle), np.sin(angle)]) * scan.ranges[:, None]
        new = hit & (self.grid.look_up(self.grid.distance, ends, 0.0) > 0.2)
        index = np.flatnonzero(new)
        if len(index) == 0:
            return np.zeros((0, 2))
        apart = np.linalg.norm(np.diff(ends[index], axis=0), axis=1) > 0.3
        groups = np.split(index, np.flatnonzero((np.diff(index) > 2) | apart) + 1)
        if len(groups) > 1 and index[0] + len(hit) - index[-1] <= 2 and np.linalg.norm(ends[index[0]] - ends[index[-1]]) < 0.3:
            groups[0] = np.r_[groups.pop(), groups[0]]             # a group that straddles the first beam
        out = []
        for group in groups:
            p = ends[group]
            if len(p) < 2 or np.linalg.norm(p.max(0) - p.min(0)) > 0.8:
                continue
            # The laser only sees the near side. The centre lies behind the closest point, halfway between the edges.
            first, last = angle[group[0]], angle[group[-1]]
            bearing = first + 0.5 * wrap(last - first)
            reach = np.sort(scan.ranges[group])[: max(1, len(group) // 3)].mean() + self.body_radius
            out.append(pose[:2] + reach * np.array([np.cos(bearing), np.sin(bearing)]))
        return np.array(out).reshape(-1, 2)

    def update(self, pose, scan):
        seen = self.detections(pose, scan)
        for t in self.tracks:
            t.state = self.F @ t.state
            t.cov = self.F @ t.cov @ self.F.T + self.Q
            t.missed += 1
        if len(seen) and self.tracks:
            where = np.array([t.state[:2] for t in self.tracks])
            gap = np.linalg.norm(where[:, None] - seen[None], axis=2)
            while gap.min() < 0.6:                                 # closest pairs first
                i, j = np.unravel_index(gap.argmin(), gap.shape)
                self._correct(self.tracks[i], seen[j])
                gap[i], gap[:, j] = np.inf, np.inf
                seen[j] = np.nan
        for z in seen[~np.isnan(seen).any(1)] if len(seen) else []:
            self.tracks.append(Track(np.r_[z, 0, 0], np.diag([0.06, 0.06, 1.0, 1.0]) ** 2, z.copy()))
        self.tracks = [t for t in self.tracks if t.missed <= 8]
        return self.people()

    def _correct(self, t, z):
        s = t.cov[:2, :2] + self.R
        gain = t.cov[:, :2] @ np.linalg.inv(s)
        t.state = t.state + gain @ (z - t.state[:2])
        t.cov = t.cov - gain @ t.cov[:2]
        t.age, t.missed = t.age + 1, 0
        t.walks |= t.age >= 4 and np.linalg.norm(t.state[:2] - t.start) > 0.25

    def people(self):
        """Everyone seen walking, also while they stand still: (n, 4) of x, y, vx, vy."""
        return np.array([t.state for t in self.tracks if t.walks]).reshape(-1, 4)

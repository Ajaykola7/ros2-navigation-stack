"""Occupancy grid: files, distances and ray casting. Row 0 is the lowest y, as in ROS."""

from __future__ import annotations

import pathlib

import numpy as np
from scipy.ndimage import distance_transform_edt


class GridMap:
    def __init__(self, occupied, resolution, origin=(0.0, 0.0), known=None):
        self.occupied = np.asarray(occupied, bool)
        self.known = np.ones_like(self.occupied) if known is None else np.asarray(known, bool)
        if self.occupied.ndim != 2 or self.known.shape != self.occupied.shape or not resolution > 0:
            raise ValueError("expected a 2D grid and a positive resolution")
        self.resolution, self.origin = float(resolution), np.asarray(origin, float)
        self._distance = None

    @property
    def shape(self):
        return self.occupied.shape

    @property
    def distance(self):
        """Distance (m) from every cell centre to the nearest occupied cell centre."""
        if self._distance is None:
            if self.occupied.any():
                self._distance = distance_transform_edt(~self.occupied) * self.resolution
            else:
                self._distance = np.full(self.shape, np.inf)
        return self._distance

    def cell(self, points):
        """Row and column of world points (..., 2)."""
        points = np.asarray(points, float)
        return (np.floor((points[..., 1] - self.origin[1]) / self.resolution).astype(int),
                np.floor((points[..., 0] - self.origin[0]) / self.resolution).astype(int))

    def center(self, row, column):
        return np.stack([self.origin[0] + (np.asarray(column) + 0.5) * self.resolution,
                         self.origin[1] + (np.asarray(row) + 0.5) * self.resolution], -1)

    def inside(self, row, column):
        return (row >= 0) & (row < self.shape[0]) & (column >= 0) & (column < self.shape[1])

    def look_up(self, field, points, outside):
        """Values of a per-cell field at world points, with a fixed value off the map."""
        row, column = self.cell(points)
        ok = self.inside(row, column)
        return np.where(ok, field[np.where(ok, row, 0), np.where(ok, column, 0)], outside)

    def raycast(self, start, angle, max_range):
        """Distance to the first occupied cell along each ray, at most max_range.

        Uses the distance field: if the nearest obstacle is 2 m away, a ray can
        safely jump almost 2 m ahead, so few steps are needed.
        """
        start, angle = np.broadcast_arrays(np.asarray(start, float), np.asarray(angle, float)[..., None])
        start, angle = start.reshape(-1, 2), angle.reshape(-1, 2)[:, 0]
        step = np.column_stack([np.cos(angle), np.sin(angle)])
        travelled, going = np.zeros(len(angle)), np.arange(len(angle))
        safe = np.maximum(self.distance - 1.5 * self.resolution, 0.25 * self.resolution)
        while len(going):
            row, column = self.cell(start[going] + step[going] * travelled[going, None])
            ok = self.inside(row, column)
            travelled[going[~ok]] = max_range
            going, row, column = going[ok], row[ok], column[ok]
            free = ~self.occupied[row, column]
            going = going[free]
            travelled[going] += safe[row[free], column[free]]
            going = going[travelled[going] < max_range]
        return np.minimum(travelled, max_range)

    def free_poses(self, count, rng, clearance=0.3):
        """Random poses at least `clearance` from every obstacle."""
        rows, columns = np.nonzero(self.known & ~self.occupied & (self.distance > clearance))
        if len(rows) == 0:
            raise ValueError("the map has no free space")
        pick = rng.integers(len(rows), size=count)
        spot = self.center(rows[pick], columns[pick]) + rng.uniform(-0.5, 0.5, (count, 2)) * self.resolution
        return np.column_stack([spot, rng.uniform(-np.pi, np.pi, count)])

    def with_boxes(self, boxes):
        """A copy with extra rectangles (low x, low y, high x, high y) filled in."""
        occupied = self.occupied.copy()
        for x0, y0, x1, y1 in boxes:
            (r0, r1), (c0, c1) = self.cell(np.array([[x0, y0], [x1, y1]]))
            occupied[max(r0, 0):max(r1 + 1, 0), max(c0, 0):max(c1 + 1, 0)] = True
        return GridMap(occupied, self.resolution, self.origin, self.known)

    # ---- files in the format of the ROS map server ---------------------------

    def save(self, path):
        """Write <path>.yaml and the image next to it."""
        path = pathlib.Path(path).with_suffix(".yaml")
        image = np.where(self.occupied, 0, np.where(self.known, 254, 205)).astype(np.uint8)[::-1]
        path.with_suffix(".pgm").write_bytes(b"P5\n%d %d\n255\n" % (image.shape[1], image.shape[0]) + image.tobytes())
        path.write_text(f"image: {path.stem}.pgm\nresolution: {self.resolution}\norigin: [{self.origin[0]}, {self.origin[1]}, 0.0]\n"
                        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")

    @classmethod
    def load(cls, path):
        path = pathlib.Path(path)
        entries = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line and not line.strip().startswith("#"))
        entries = {key.strip(): value.strip() for key, value in entries.items()}
        missing = {"image", "resolution", "origin"} - entries.keys()
        if missing:
            raise ValueError(f"{path} has no {', '.join(sorted(missing))}")
        origin = [float(v) for v in entries["origin"].strip("[]").split(",")]
        if len(origin) > 2 and abs(origin[2]) > 1e-9:
            raise ValueError("rotated maps are not supported")
        image = read_pgm(path.parent / entries["image"].strip("\"'"))[::-1].astype(float)
        blocked = image / 255 if entries.get("negate", "0") in ("1", "true") else (255 - image) / 255
        occupied = blocked > float(entries.get("occupied_thresh", 0.65))
        free = blocked < float(entries.get("free_thresh", 0.196))
        return cls(occupied, float(entries["resolution"]), origin[:2], occupied | free)


def read_pgm(path):
    """Binary PGM with 8 bits per pixel."""
    data = pathlib.Path(path).read_bytes()
    fields, at = [], 0
    while len(fields) < 4:
        while data[at:at + 1].isspace():
            at += 1
        if data[at:at + 1] == b"#":
            at = data.index(b"\n", at)
            continue
        end = at
        while end < len(data) and not data[end:end + 1].isspace():
            end += 1
        if end == at:
            raise ValueError(f"{path} is cut short")
        fields.append(data[at:end])
        at = end
    if fields[0] != b"P5" or int(fields[3]) > 255:
        raise ValueError(f"{path} is not an 8-bit binary PGM")
    width, height = int(fields[1]), int(fields[2])
    pixels = np.frombuffer(data, np.uint8, offset=at + 1)
    if len(pixels) < width * height:
        raise ValueError(f"{path} is cut short")
    return pixels[:width * height].reshape(height, width)


def office_map(resolution=0.05):
    """A made-up 20 x 14 m office: a corridor, six rooms and some furniture."""
    width, height, t = 20.0, 14.0, 0.15
    walls = [(0, 0, width, t), (0, height - t, width, height), (0, 0, t, height), (width - t, 0, width, height)]

    def wall(x0, y0, x1, y1, *doors):
        """A wall along x or y with gaps (start, length)."""
        along_x = x1 - x0 > y1 - y0
        at = x0 if along_x else y0
        for start, length in sorted(doors) + [(x1 if along_x else y1, 0.0)]:
            walls.append((at, y0, start, y0 + t) if along_x else (x0, at, x0 + t, start))
            at = start + length

    wall(0, 5.0, width, 5.0, (2.6, 1.1), (9.0, 1.2), (16.2, 1.1))                  # south side of the corridor
    wall(0, 7.6, width, 7.6, (4.4, 1.1), (11.6, 1.1), (17.4, 1.2))                 # north side
    wall(6.4, 0, 6.4, 5.0, (3.4, 1.0))
    wall(13.2, 0, 13.2, 5.0)
    wall(7.8, 7.6, 7.8, height, (11.6, 1.1))
    wall(14.4, 7.6, 14.4, height)
    furniture = [(0.8, 1.0, 2.2, 1.8), (4.4, 0.6, 5.6, 1.2), (4.9, 3.9, 6.2, 4.4), (8.2, 1.6, 10.4, 2.6), (11.8, 0.4, 12.9, 1.6),
                 (12.4, 4.0, 13.0, 4.7), (14.6, 1.4, 15.4, 3.2), (17.6, 0.8, 18.9, 1.5), (18.9, 3.2, 19.6, 4.6),
                 (0.5, 9.0, 1.1, 11.4), (3.2, 10.2, 5.0, 11.4), (6.4, 13.0, 7.6, 13.6), (9.4, 9.6, 10.0, 12.2), (11.8, 10.6, 13.2, 11.4),
                 (15.4, 12.2, 17.2, 13.0), (18.4, 9.6, 19.2, 11.0), (0.4, 6.9, 1.8, 7.4), (14.0, 5.3, 14.8, 5.7)]
    empty = GridMap(np.zeros((int(round(height / resolution)), int(round(width / resolution))), bool), resolution)
    shrink = resolution * 1e-3                                                      # keep edges on their own side of a cell border
    return empty.with_boxes([(x0, y0, x1 - shrink, y1 - shrink) for x0, y0, x1, y1 in walls + furniture])

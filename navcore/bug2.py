"""Bug2, the classic mapless method, for comparison: drive at the goal, and follow the wall when something is in the way."""

import numpy as np

from .geometry import wrap


class Bug2:
    def __init__(self, start, goal, wall_gap=0.5):
        self.start, self.goal, self.wall_gap = np.asarray(start, float)[:2], np.asarray(goal, float)[:2], wall_gap
        self.following, self.hit_distance, self.since = False, np.inf, 0

    def command(self, pose, scan):
        angle = wrap(scan.angles)

        def nearest(low, high):
            part = (angle > np.radians(low)) & (angle < np.radians(high))
            return float(scan.ranges[part].min())

        left = np.linalg.norm(self.goal - pose[:2])
        bearing = float(wrap(np.arctan2(*(self.goal - pose[:2])[::-1]) - pose[2]))
        front = nearest(-35, 35)
        if left < 0.2:
            return 0.0, 0.0
        if not self.following:
            if front < 0.55 and left > front:
                self.following, self.hit_distance, self.since = True, left, 0
            else:
                return (0.0 if abs(bearing) > 0.6 else min(0.6, 0.1 + left)), float(np.clip(2 * bearing, -1.5, 1.5))
        self.since += 1
        line = self.goal - self.start
        offset = abs(line[0] * (pose[1] - self.start[1]) - line[1] * (pose[0] - self.start[0])) / max(np.linalg.norm(line), 1e-6)
        towards = np.abs(wrap(angle - bearing)) < 0.5
        if self.since > 20 and offset < 0.2 and left < self.hit_distance - 0.3 and scan.ranges[towards].min() > 0.6:
            self.following = False                                 # back on the line from start to goal, and closer than before
            return 0.0, float(np.clip(2 * bearing, -1.5, 1.5))
        if front < 0.55:
            return 0.0, 1.2                                        # turn left, keeping the wall on the right
        side, ahead = nearest(-110, -70), nearest(-65, -35)
        if side > 1.2 and ahead > 1.2:
            return 0.3, -0.75                                      # the wall ended: go round the corner
        return 0.4, float(np.clip(1.6 * (self.wall_gap - min(side, 0.8 * ahead)), -0.9, 0.9) * 1.0)

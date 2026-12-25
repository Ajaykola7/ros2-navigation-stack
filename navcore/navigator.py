"""The whole loop: localize, look around, plan, steer, and get unstuck when that fails."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .control import Mppi, MppiOptions, pure_pursuit
from .geometry import wrap
from .gridmap import GridMap
from .localization import Localizer, LocalizerOptions
from .perception import ObstacleLayer, PeopleTracker
from .planner import GoalField
from .simulator import ROBOT_RADIUS


@dataclass
class NavigatorOptions:
    controller: str = "mppi"                # or "pursuit"
    predict_people: bool = True
    goal_tolerance: float = 0.2             # m
    replan_every: int = 5                   # steps
    stuck_after: float = 6.0                # seconds without getting closer


class Navigator:
    def __init__(self, grid: GridMap, pose=None, seed=0, options=None, localizer_options: LocalizerOptions = None, dt=0.1):
        self.options, self.grid, self.dt = options or NavigatorOptions(), grid, dt
        self.localizer = Localizer(grid, pose, seed=seed, options=localizer_options)
        self.layer, self.tracker = ObstacleLayer(grid), PeopleTracker(grid, dt)
        self.mppi = Mppi(MppiOptions(predict_people=self.options.predict_people, dt=dt), seed)
        self.goal = self.field = self.path = None
        self.obstacles, self.people = grid, np.zeros((0, 4))
        self.speed, self.status = np.zeros(2), "idle"
        self._count, self._best, self._since, self._escape = 0, np.inf, 0.0, 0

    def go_to(self, goal):
        self.goal, self.field, self.path = np.asarray(goal, float)[:2], None, None
        self._best, self._since, self._escape, self.status = np.inf, 0.0, 0, "driving"
        self.mppi.reset()

    @property
    def pose(self):
        return self._pose

    def step(self, odometry, scan):
        """One control cycle. Returns forward speed and turn rate."""
        self._pose = pose = self.localizer.update(odometry, scan)
        if not self.localizer.localized():
            if self.status == "idle":
                return self._send((0.0, 0.0))
            return self._look_around(scan)
        self.people = self.tracker.update(pose, scan)
        self.layer.update(pose, scan)
        if self.options.controller == "mppi":
            self.layer.remove(self.people[:, :2], 0.4)             # this controller deals with people separately
        if self.goal is None or self.status == "arrived":
            return self._send((0.0, 0.0))
        if np.linalg.norm(pose[:2] - self.goal) < self.options.goal_tolerance:
            self.status = "arrived"
            return self._send((0.0, 0.0))
        if self.field is None or self._count % self.options.replan_every == 0:
            self._plan(pose)
        self._count += 1
        if not np.isfinite(self.field.cost).any() or self.path is None:
            self.status = "no way through"
            return self._send((0.0, 0.5))                          # keep looking; the way may clear
        self.status = "driving"
        return self._send(self._unstick(pose) or self._steer(pose, scan))

    def _plan(self, pose):
        self.obstacles = self.layer.combined()
        self.field = GoalField(self.obstacles, self.goal)
        if not self.field.reachable or self.field.path(pose) is None:
            self.field = GoalField(self.grid, self.goal)           # blocked as far as we can see: plan on the bare map
        self.path = self.field.path(pose)

    def _steer(self, pose, scan):
        if self.options.controller == "mppi":
            return tuple(self.mppi.command(pose, self.speed, self.field, self.obstacles, self.people))
        command = pure_pursuit(pose, self.path)
        front = np.abs(wrap(scan.angles)) < 0.5
        if command[0] > 0 and scan.ranges[front].min() < ROBOT_RADIUS + 0.3:
            command[0] = 0.0                                       # emergency stop
        return tuple(command)

    def _unstick(self, pose):
        """If the goal has not come closer for a while, back off and turn before trying again."""
        left = float(self.field.at(pose[None, :2])[0])
        if left < self._best - 0.1:
            self._best, self._since = left, 0.0
        self._since += self.dt
        if self._since > self.options.stuck_after and self._escape == 0:
            self._escape, self._since, self._best = 15, 0.0, np.inf
            self.mppi.reset()
        if self._escape == 0:
            return None
        self._escape -= 1
        behind = pose[:2] - 0.25 * np.array([np.cos(pose[2]), np.sin(pose[2])])
        room = float(self.obstacles.look_up(self.obstacles.distance, behind, 0.0)) > ROBOT_RADIUS + 0.08
        room = room and all(np.linalg.norm(p[:2] - behind) > 2 * ROBOT_RADIUS + 0.1 for p in self.people)
        return (-0.2, 0.0) if room and self._escape > 7 else (0.0, 1.0)

    def _look_around(self, scan):
        """Not sure where we are: turn on the spot, and creep forward if there is room, to see something new."""
        self.status = "finding myself"
        front = np.abs(wrap(scan.angles)) < 0.5
        return self._send((0.3, 0.3) if scan.ranges[front].min() > 1.0 else (0.0, 1.0))

    def _send(self, command):
        self.speed = np.asarray(command, float)
        return self.speed

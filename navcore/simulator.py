"""A small world to drive in: a two-wheeled robot with noisy odometry, a noisy LiDAR, boxes nobody put on the map, and people."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import compose, move, relative, wrap
from .gridmap import GridMap

ROBOT_RADIUS = 0.25
MAX_SPEED, MAX_TURN = 0.8, 1.8
MAX_ACCELERATION, MAX_TURN_ACCELERATION = 1.0, 4.0


@dataclass
class Scan:
    ranges: np.ndarray               # m; max_range where nothing was hit
    angles: np.ndarray               # rad, relative to the robot
    max_range: float

    def points(self):
        """End points of the beams that hit something, in the robot frame."""
        hit = self.ranges < self.max_range - 1e-6
        return np.column_stack([self.ranges[hit] * np.cos(self.angles[hit]), self.ranges[hit] * np.sin(self.angles[hit])])


class Person:
    """Walks back and forth along a route, and stops rather than walk into the robot."""

    RADIUS = 0.25

    def __init__(self, route, speed, start=0.0):
        self.route, self.speed = np.asarray(route, float), speed
        self.length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.route, axis=0), axis=1))]
        self.at, self.direction, self.velocity = float(start) % self.length[-1], 1, np.zeros(2)

    def position(self, at=None):
        at = self.at if at is None else at
        return np.array([np.interp(at, self.length, self.route[:, k]) for k in (0, 1)])

    def step(self, dt, robot):
        here, ahead = self.position(), self.at + self.direction * self.speed * dt
        if not 0 <= ahead <= self.length[-1]:
            self.direction *= -1
            ahead = float(np.clip(ahead, 0, self.length[-1]))
        there = self.position(ahead)
        gap = np.linalg.norm(robot[:2] - there)
        if gap < self.RADIUS + ROBOT_RADIUS + 0.15 and gap < np.linalg.norm(robot[:2] - here):
            self.velocity = np.zeros(2)
            return
        self.at, self.velocity = ahead, (there - here) / dt


class Simulator:
    def __init__(self, world: GridMap, pose, people=(), seed=0, beams=180, max_range=8.0, dt=0.1):
        self.world, self.pose, self.people = world, np.asarray(pose, float), list(people)
        self.rng, self.dt, self.max_range = np.random.default_rng(seed), dt, max_range
        self.angles = np.linspace(-np.pi, np.pi, beams, endpoint=False)
        self.odometry = np.zeros(3)
        self.speed = np.zeros(2)                                    # actual forward speed and turn rate
        self.time, self.collided = 0.0, False

    def step(self, command):
        """Drive one time step. The wheels slip, so odometry only roughly agrees with what happened."""
        wanted = np.clip(np.nan_to_num(np.asarray(command, float)), [-MAX_SPEED, -MAX_TURN], [MAX_SPEED, MAX_TURN])
        change = np.array([MAX_ACCELERATION, MAX_TURN_ACCELERATION]) * self.dt
        self.speed = self.speed + np.clip(wanted - self.speed, -change, change)
        v, w = self.speed
        before = self.pose
        self.pose = move(before, v + self.rng.normal(0, 0.05) * abs(v), w + self.rng.normal(0, 0.05) * abs(w) + self.rng.normal(0, 0.02) * abs(v), self.dt)
        measured = move(np.zeros(3), v * 1.02, w * 0.98 + 0.01 * v, self.dt)        # slightly wrong wheel size and spacing
        self.odometry = compose(self.odometry, measured)
        for person in self.people:
            person.step(self.dt, self.pose)
        self.time += self.dt
        touching = self.clearance() < 0
        self.collided |= touching
        if touching:
            self.pose, self.speed = before, np.zeros(2)

    def clearance(self):
        """Gap (m) between the robot's hull and the nearest thing, negative when they overlap."""
        walls = float(self.world.look_up(self.world.distance, self.pose[:2], 0.0)) - ROBOT_RADIUS - 0.5 * self.world.resolution
        return min([walls] + [self.clearance_to(p) for p in self.people])

    def clearance_to(self, person):
        return float(np.linalg.norm(person.position() - self.pose[:2])) - ROBOT_RADIUS - person.RADIUS

    def scan(self):
        angle = self.pose[2] + self.angles
        ranges = self.world.raycast(self.pose[:2], angle, self.max_range)
        for person in self.people:
            ranges = np.minimum(ranges, ray_circle(self.pose[:2], angle, person.position(), person.RADIUS))
        noisy = np.clip(ranges + self.rng.normal(0, 0.02, len(ranges)), 0.02, self.max_range)
        noisy[ranges >= self.max_range] = self.max_range
        noisy[self.rng.random(len(ranges)) < 0.01] = self.max_range                   # a beam that never came back
        return Scan(noisy, self.angles, self.max_range)

    def teleport(self, pose):
        """Pick the robot up and put it down somewhere else. Odometry does not notice."""
        self.pose, self.speed = np.asarray(pose, float), np.zeros(2)


def ray_circle(start, angle, center, radius):
    """Distance along each ray to a circle, or infinity."""
    to = np.asarray(center) - start
    along = np.cos(angle) * to[0] + np.sin(angle) * to[1]
    beside = np.sin(angle) * to[0] - np.cos(angle) * to[1]
    inside = radius ** 2 - beside ** 2
    reach = along - np.sqrt(np.maximum(inside, 0))
    return np.where((inside >= 0) & (reach > 0), reach, np.inf)


__all__ = ["Person", "Scan", "Simulator", "ray_circle", "ROBOT_RADIUS", "MAX_SPEED", "MAX_TURN", "relative", "wrap"]

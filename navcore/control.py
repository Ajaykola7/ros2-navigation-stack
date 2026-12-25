"""Choosing the next command: predictive control, and pure pursuit to compare it with."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import wrap
from .simulator import MAX_ACCELERATION, MAX_SPEED, MAX_TURN, MAX_TURN_ACCELERATION, ROBOT_RADIUS


@dataclass
class MppiOptions:
    samples: int = 700
    steps: int = 28
    dt: float = 0.1
    noise: tuple = (0.25, 0.7)              # spread of the random changes to speed and turn rate
    temperature: float = 0.25
    facing: float = 0.8                     # reward for facing the way to the goal at the end of the plan
    reverse: float = 2.5                    # price of driving backwards, so that it turns round instead
    predict_people: bool = True             # expect people to keep walking, rather than stand where they are
    person_gap: float = 0.35                # distance to keep from people, hull to hull (m)
    person_margin: float = 0.12             # closer than this counts as a collision


class Mppi:
    """Model predictive path integral control (Williams et al., 2017).

    Tries hundreds of random variations of the current plan in a simple model of
    the robot, scores where each one ends up, and averages them with the good
    ones counting most. Nothing has to be differentiable, so the cost can ask
    directly: does this hit something, and how much is left to the goal?
    """

    def __init__(self, options=None, seed=0):
        self.options, self.rng = options or MppiOptions(), np.random.default_rng(seed)
        self.plan = np.zeros((self.options.steps, 2))

    def reset(self):
        self.plan[:] = 0

    def command(self, pose, speed, field, obstacles, people=np.zeros((0, 4))):
        """Best speed and turn rate now, given the goal field, the obstacle grid and the people around."""
        o = self.options
        self.plan = np.vstack([self.plan[1:], self.plan[-1:]])
        noise = self.rng.normal(size=(o.samples, o.steps, 2)) * o.noise
        for k in range(1, o.steps):                                # smooth in time: robots do not jitter
            noise[:, k] = 0.7 * noise[:, k - 1] + 0.714 * noise[:, k]
        noise[0] = 0                                               # always consider the old plan ...
        tries = self.plan + noise
        tries[1] = 0                                               # ... and stopping
        left = float(field.at(np.asarray(pose)[None, :2])[0])      # slow down on arrival, or the turning circle misses the goal
        tries[:, :, 0] = np.clip(tries[:, :, 0], -0.25, min(MAX_SPEED, 0.15 + 0.9 * left))
        tries[:, :, 1] = np.clip(tries[:, :, 1], -MAX_TURN, MAX_TURN)
        cost = self.cost(self.rollout(pose, speed, tries), tries, pose, field, obstacles, people)
        weight = np.exp(-(cost - cost.min()) / o.temperature)
        weight /= weight.sum()
        self.plan = np.einsum("k,kti->ti", weight, tries)
        return self.plan[0].copy()

    def rollout(self, pose, speed, commands):
        """Positions and headings (samples, steps, 3) when the commands are followed as well as the motors allow."""
        o = self.options
        actual = np.empty_like(commands)
        now = np.broadcast_to(np.asarray(speed, float), (len(commands), 2))
        change = np.array([MAX_ACCELERATION, MAX_TURN_ACCELERATION]) * o.dt
        for k in range(commands.shape[1]):
            now = now + np.clip(commands[:, k] - now, -change, change)
            actual[:, k] = now
        turn = np.cumsum(actual[:, :, 1] * o.dt, 1)
        middle = pose[2] + turn - 0.5 * actual[:, :, 1] * o.dt
        return np.stack([pose[0] + np.cumsum(actual[:, :, 0] * np.cos(middle) * o.dt, 1),
                         pose[1] + np.cumsum(actual[:, :, 0] * np.sin(middle) * o.dt, 1), pose[2] + turn], -1)

    def cost(self, states, commands, pose, field, obstacles, people):
        o = self.options
        gap = obstacles.look_up(obstacles.distance, states[:, :, :2], 0.0) - ROBOT_RADIUS
        now = float(obstacles.look_up(obstacles.distance, pose[:2], 0.0)) - ROBOT_RADIUS
        danger = 60.0 * (gap < min(0.03, now - 0.01)).any(1) + 1.2 * np.exp(-np.maximum(gap, 0) / 0.08).mean(1) * 5
        remaining = field.at(states[:, :, :2])
        progress = 2.0 * remaining[:, -1] + 1.0 * remaining.mean(1)
        if remaining[:, 0].min() > 0.5:                            # face the way to go, or turning round never looks worthwhile
            around = np.linspace(-np.pi, np.pi, 24, endpoint=False)
            ring = field.at(pose[:2] + 0.6 * np.column_stack([np.cos(around), np.sin(around)]))
            progress = progress + o.facing * (1 - np.cos(states[:, -1, 2] - around[ring.argmin()]))
        effort = 0.05 * (np.diff(commands, axis=1) ** 2).sum((1, 2)) + o.reverse * (commands[:, :, 0] < -0.02).mean(1)
        if len(people):
            danger = danger + self._people_cost(states, pose, people)
        return danger + progress + effort

    def _people_cost(self, states, pose, people):
        """Keep away from where people are, and do not drive across where they are heading.

        Someone walking may carry on or may stop to let the robot pass. Expecting
        only the first is dangerous: the robot then drives at a person who has
        stopped, sure that they will be gone in time. So both futures count. The
        walking one only counts while the robot moves, which makes waiting a good
        answer when somebody comes straight at it.
        """
        o = self.options
        time = (np.arange(o.steps) + 1) * o.dt
        trust = np.exp(-time / 2.5)                                                                   # a guess far ahead is worth less
        step = np.linalg.norm(np.diff(states[:, :, :2], axis=1, prepend=states[:, :1, :2]), axis=2)
        moving = np.clip(step / (0.3 * o.dt), 0, 1)
        # If someone is already closer than the margin, only getting closer still is a collision. Otherwise every
        # option would be equally bad and the robot would freeze, or leave by the wrong side.
        now = np.linalg.norm(people[:, :2] - pose[:2], axis=1) - 2 * ROBOT_RADIUS
        margin = np.minimum(o.person_margin, now - 0.01)[None, :, None]
        total = np.zeros(len(states))
        for velocity, counts in ((np.zeros_like(people[:, 2:]), np.ones_like(moving)), (people[:, 2:], moving))[: 1 + o.predict_people]:
            where = people[:, None, :2] + velocity[:, None] * time[None, :, None]                     # (people, steps, 2)
            away = np.linalg.norm(states[:, None, :, :2] - where[None], axis=3) - 2 * ROBOT_RADIUS    # hull to hull
            scale = trust * counts[:, None]
            total += (40.0 * (away < margin) * scale).max((1, 2)) + (6.0 * np.clip(1 - away / o.person_gap, 0, 1) ** 2 * scale).mean(2).sum(1)
        return total


def pure_pursuit(pose, path, look_ahead=0.6):
    """Steer towards a point a little further along the path. Slows down in turns and near the goal."""
    gaps = np.linalg.norm(path - pose[:2], axis=1)
    nearest = int(gaps.argmin())
    ahead = np.flatnonzero(gaps[nearest:] >= look_ahead)
    target = path[nearest + ahead[0]] if len(ahead) else path[-1]
    bearing = float(wrap(np.arctan2(target[1] - pose[1], target[0] - pose[0]) - pose[2]))
    if abs(bearing) > 1.0:
        return np.array([0.0, np.clip(2.0 * bearing, -MAX_TURN, MAX_TURN)])
    reach = max(np.linalg.norm(target - pose[:2]), 0.1)
    v = min(0.7, 1.0 * np.linalg.norm(path[-1] - pose[:2]) + 0.05) * (1 - 0.6 * abs(bearing))
    return np.array([v, np.clip(2 * v * np.sin(bearing) / reach, -MAX_TURN, MAX_TURN)])

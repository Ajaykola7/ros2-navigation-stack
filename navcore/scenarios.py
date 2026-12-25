"""Random but repeatable trips through the office, with people and boxes in the way."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gridmap import GridMap
from .planner import GoalField
from .simulator import Person, Simulator


@dataclass
class Trip:
    start: np.ndarray
    goal: np.ndarray
    simulator: Simulator
    shortest: float                          # length of the planned path on the real world, for reference (m)


def make_trip(grid: GridMap, seed, people=5, boxes=3, minimum=8.0):
    """A start and a goal at least `minimum` metres apart, with obstacles that still leave a way through."""
    rng = np.random.default_rng(seed)
    while True:
        start, goal = grid.free_poses(2, rng, 0.5)
        clutter = []
        while len(clutter) < boxes:
            x, y = grid.free_poses(1, rng, 0.1)[0, :2]
            w, h = rng.uniform(0.2, 0.5, 2)
            if min(np.hypot(x - start[0], y - start[1]), np.hypot(x - goal[0], y - goal[1])) > 1.0:
                clutter.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        world = grid.with_boxes(clutter)
        field = GoalField(world, goal, radius=0.35)
        path = field.path(start)
        if path is None or not np.isfinite(field.at(start[None, :2], np.inf)[0]):
            continue
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if length >= minimum:
            break
    crowd = []
    while len(crowd) < people:
        a, b = world.free_poses(2, rng, 0.45)
        route = GoalField(world, b, radius=0.3).path(a)
        if route is None:
            continue
        total = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        person = Person(route[::4] if len(route) > 8 else route, rng.uniform(0.4, 1.0), rng.uniform(0, total)) if total > 4 else None
        if person is not None and np.linalg.norm(person.position() - start[:2]) > 1.5:
            crowd.append(person)
    return Trip(start, goal, Simulator(world, start, crowd, seed), length)


def run_trip(trip, controller, limit=120.0, on_step=None):
    """Drive until the goal, a collision or the time limit. `controller(simulator, scan)` returns a command."""
    sim, closest, travelled, last = trip.simulator, np.inf, 0.0, trip.simulator.pose[:2].copy()
    while sim.time < limit:
        sim.step(controller(sim, sim.scan()))
        travelled += float(np.linalg.norm(sim.pose[:2] - last))
        last = sim.pose[:2].copy()
        if sim.people:
            closest = min(closest, min(sim.clearance_to(p) for p in sim.people))
        if on_step:
            on_step(sim)
        if sim.collided:
            return {"result": "collision", "time": sim.time, "travelled": travelled, "closest_person": closest}
        if np.linalg.norm(sim.pose[:2] - trip.goal[:2]) < 0.3 and abs(sim.speed[0]) < 0.05:
            return {"result": "arrived", "time": sim.time, "travelled": travelled, "closest_person": closest}
    return {"result": "timeout", "time": sim.time, "travelled": travelled, "closest_person": closest}

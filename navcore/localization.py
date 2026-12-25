"""Where am I? Monte Carlo localization: many guesses, kept or dropped by how well each explains the laser scan.

Four additions make it practical. The number of guesses adapts to how spread out
they are (KLD sampling). The first guesses are found coarse to fine: scattered
over a whole building, so few of them land near the true pose that a lookalike
room often wins. The same search adds new guesses when the old ones explain too
little of a scan, so it recovers after being carried away. And a beam that hits
something not on the map only counts a little.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import compose, relative, wrap


@dataclass
class LocalizerOptions:
    min_particles: int = 400
    max_particles: int = 12000
    beams: int = 60                         # beams used per update
    hit_sigma: float = 0.08                 # expected distance between a beam's end and the map (m)
    hit_share: float = 0.85                 # the rest of the beams may end anywhere
    temper: float = 0.35                    # beams are not independent, so each counts for less than one
    noise: tuple = (0.10, 0.10, 0.15, 0.02)  # turn per turn, turn per metre, distance per metre, distance per turn
    min_move: float = 0.04                  # update once the robot has moved this far (m) ...
    min_turn: float = 0.04                  # ... or turned this much (rad)
    coarse_to_fine: bool = True             # search the map in stages instead of scattering the first guesses
    recovery: bool = True                   # look elsewhere when the map stops explaining the scan
    lost_below: float = 0.65                # share of beams the map must explain. At the true pose it is above 0.67 in 98 %
                                            # of scans even in a crowd; at a random wrong pose it is about 0.16


class Localizer:
    def __init__(self, grid, pose=None, spread=(0.3, 0.3, 0.2), seed=0, options=None):
        """Start around a pose, or anywhere on the map if none is given."""
        self.grid, self.options, self.rng = grid, options or LocalizerOptions(), np.random.default_rng(seed)
        self._floor = (1 - self.options.hit_share) * 0.2
        self._likelihood = self._likelihood_map(self.options.hit_sigma)
        self._blurred = [(sigma, self._likelihood_map(sigma)) for sigma in (0.30, 0.15)]
        self.match = 1.0                    # share of beams the map explains at the estimate, smoothed
        self._odometry = None
        self._first, self._anywhere = True, pose is None
        if pose is None:
            self.particles = grid.free_poses(self.options.max_particles, self.rng, 0.2)
        else:
            self.particles = np.asarray(pose, float) + self.rng.normal(size=(2000, 3)) * spread
            self.particles[:, 2] = wrap(self.particles[:, 2])
        self.weights = np.full(len(self.particles), 1 / len(self.particles))
        self.pose, self.spread = self._summary()

    def update(self, odometry, scan):
        """Use a new odometry pose and scan. Returns the best estimate of the pose on the map."""
        odometry = np.asarray(odometry, float)
        if self._odometry is None:
            self._odometry = odometry
        step = relative(self._odometry, odometry)
        moved = np.hypot(step[0], step[1]) > self.options.min_move or abs(step[2]) > self.options.min_turn
        if not moved and not self._first:
            return compose(self.pose, step)                        # standing still teaches nothing new
        self._odometry = odometry
        self._predict(step)
        if self._first and self._anywhere and self.options.coarse_to_fine:
            self.particles = self.search(scan, 4000, 40000)
            self.weights = np.full(len(self.particles), 1 / len(self.particles))
        self._first = False
        fit = self.fit(self.particles, scan)
        self.weights = self.weights * np.exp((fit - fit.max()) * self.options.temper * self.options.beams)
        self.weights /= self.weights.sum()
        self.pose, self.spread = self._summary()
        self.match += 0.3 * (self.explained(self.pose, scan) - self.match)
        self._resample(scan)
        return self.pose

    def _predict(self, step):
        """Move every particle by the odometry step plus its own share of the likely error."""
        n, a = len(self.particles), self.options.noise
        distance = np.hypot(step[0], step[1])
        heading = np.arctan2(step[1], step[0]) if distance > 0.005 else 0.0
        turn = np.sqrt((a[0] * step[2]) ** 2 + (a[1] * distance) ** 2) + 1e-3
        stretch = np.sqrt((a[2] * distance) ** 2 + (a[3] * step[2]) ** 2) + 1e-3
        first = heading + self.rng.normal(0, turn, n)
        length = distance + self.rng.normal(0, stretch, n)
        second = step[2] - heading + self.rng.normal(0, turn, n)
        self.particles = compose(self.particles, np.column_stack([length * np.cos(first), length * np.sin(first), first + second]))

    def _likelihood_map(self, sigma):
        """How likely a beam is to end in each cell."""
        return self.options.hit_share * np.exp(-0.5 * (np.minimum(self.grid.distance, 5.0) / sigma) ** 2) + self._floor

    def search(self, scan, count, tries):
        """Poses anywhere on the map that fit a scan.

        Starts with a blurred map, on which a rough guess already scores well,
        then sharpens it while the guesses close in.
        """
        poses = self.grid.free_poses(tries, self.rng, 0.2)
        sharpness = self.options.temper * self.options.beams
        if self.options.coarse_to_fine:
            for sigma, likelihood in self._blurred:
                fit = np.concatenate([self.fit(part, scan, likelihood) for part in np.array_split(poses, 1 + len(poses) // 5000)])
                weight = np.exp(0.5 * sharpness * (fit - fit.max()))
                poses = poses[systematic(weight / weight.sum(), min(6000, tries), self.rng)]
                poses = poses + self.rng.normal(size=poses.shape) * (0.4 * sigma, 0.4 * sigma, 0.35 * sigma)
        fit = self.fit(poses, scan)
        weight = np.exp(sharpness * (fit - fit.max()))
        return poses[systematic(weight / weight.sum(), count, self.rng)]

    def fit(self, poses, scan, likelihood=None):
        """Mean log-likelihood per beam of a scan, for each pose."""
        likelihood = self._likelihood if likelihood is None else likelihood
        use = np.linspace(0, len(scan.ranges), self.options.beams, endpoint=False).astype(int)
        hit = scan.ranges[use] < scan.max_range - 1e-6
        ranges, angles = scan.ranges[use][hit], scan.angles[use][hit]
        if len(ranges) == 0:
            return np.zeros(len(poses))
        angle = poses[:, 2:3] + angles
        ends = np.stack([poses[:, :1] + ranges * np.cos(angle), poses[:, 1:2] + ranges * np.sin(angle)], -1)
        value = np.log(self.grid.look_up(likelihood, ends, self._floor)).mean(1)
        blocked = self.grid.look_up(self.grid.occupied, poses[:, :2], True)          # nobody stands inside a wall
        return np.where(blocked, np.log(self._floor), value)

    def explained(self, pose, scan, tolerance=0.15):
        """Share of the beams that end at something on the map."""
        hit = scan.ranges < scan.max_range - 1e-6
        if not hit.any():
            return 1.0
        angle = pose[2] + scan.angles[hit]
        ends = pose[:2] + scan.ranges[hit, None] * np.column_stack([np.cos(angle), np.sin(angle)])
        return float((self.grid.look_up(self.grid.distance, ends, np.inf) < tolerance).mean())

    def _resample(self, scan):
        """Draw a new set of particles, as many as the spread of the old one calls for."""
        o = self.options
        effective = 1 / (self.weights ** 2).sum()
        share = max(0.0, 1 - self.match / o.lost_below) if o.recovery else 0.0
        if effective > 0.5 * len(self.weights) and share == 0:
            return
        bins = np.column_stack([np.floor(self.particles[:, :2] / 0.25), np.floor(self.particles[:, 2] / np.radians(15))])
        occupied = len(np.unique(bins[self.weights > 1e-3 / len(self.weights)], axis=0))
        count = int(np.clip(kld_count(occupied), o.min_particles, o.max_particles))
        fresh = int(share * count)
        keep = systematic(self.weights, count - fresh, self.rng)
        particles = [self.particles[keep]]
        if fresh:
            particles.append(self.search(scan, fresh, 8000))
        self.particles = np.concatenate(particles)
        self.weights = np.full(len(self.particles), 1 / len(self.particles))

    def _summary(self):
        """Mean of the heaviest cluster, not of everything: the average of two rooms is a wall."""
        bins = np.floor(self.particles[:, :2] / 0.5).astype(int)
        keys, index = np.unique(bins, axis=0, return_inverse=True)
        heaviest = keys[np.bincount(index.ravel(), self.weights).argmax()]
        near = (np.abs(bins - heaviest) <= 1).all(1)
        w = self.weights[near] / self.weights[near].sum()
        p = self.particles[near]
        mean = np.array([w @ p[:, 0], w @ p[:, 1], np.arctan2(w @ np.sin(p[:, 2]), w @ np.cos(p[:, 2]))])
        everywhere = self.particles[:, :2] - mean[:2]
        return mean, float(np.sqrt(self.weights @ (everywhere ** 2).sum(1)))

    def localized(self, limit=0.35):
        """Have the particles agreed on one place?"""
        return self.spread < limit


def kld_count(bins, error=0.05, z=2.33):
    """Particles needed so that, with 99 % confidence, the approximation error stays below `error` (Fox, 2003)."""
    if bins <= 1:
        return 0
    k = bins - 1
    a = 2 / (9 * k)
    return k / (2 * error) * (1 - a + np.sqrt(a) * z) ** 3


def systematic(weights, count, rng):
    """Indices drawn in proportion to the weights, evenly spaced to keep the luck out of it."""
    if count <= 0:
        return np.zeros(0, int)
    return np.minimum(np.searchsorted(np.cumsum(weights), (np.arange(count) + rng.random()) / count), len(weights) - 1)

import pathlib
import tempfile
import unittest

import numpy as np

from navcore.bug2 import Bug2
from navcore.control import Mppi, MppiOptions, pure_pursuit
from navcore.geometry import compose, move, relative, wrap
from navcore.gridmap import GridMap, office_map, read_pgm
from navcore.localization import Localizer, LocalizerOptions, kld_count, systematic
from navcore.navigator import Navigator, NavigatorOptions
from navcore.perception import ObstacleLayer, PeopleTracker
from navcore.planner import GoalField
from navcore.scenarios import make_trip, run_trip
from navcore.simulator import MAX_SPEED, ROBOT_RADIUS, Person, Simulator, ray_circle

OFFICE = office_map()


def empty_room(width=10.0, height=8.0, resolution=0.05):
    cells = np.zeros((int(height / resolution), int(width / resolution)), bool)
    cells[[0, -1]] = cells[:, [0, -1]] = True
    return GridMap(cells, resolution)


class Geometry(unittest.TestCase):
    def test_compose_and_relative_undo_each_other(self):
        rng = np.random.default_rng(0)
        a, b = rng.uniform(-3, 3, (2, 200, 3))
        got = compose(a, relative(a, b))
        np.testing.assert_allclose(got[:, :2], b[:, :2], atol=1e-12)
        np.testing.assert_allclose(wrap(got[:, 2] - b[:, 2]), 0, atol=1e-12)

    def test_arcs(self):
        np.testing.assert_allclose(move((1, 2, np.pi / 2), 0.5, 0.0, 2.0), (1, 3, np.pi / 2), atol=1e-12)
        np.testing.assert_allclose(move((0, 0, 0), 1.0, np.pi / 2, 1.0), (2 / np.pi, 2 / np.pi, np.pi / 2), atol=1e-12)   # quarter circle
        fine = np.zeros(3)
        for _ in range(10000):
            fine = move(fine, 0.7, 1.1, 1e-4)
        np.testing.assert_allclose(move((0, 0, 0), 0.7, 1.1, 1.0), fine, atol=1e-9)


class Map(unittest.TestCase):
    def test_raycast_against_tiny_steps(self):
        rng = np.random.default_rng(0)
        start, angle = OFFICE.free_poses(300, rng, 0.1)[:, :2], rng.uniform(-np.pi, np.pi, 300)
        along = np.arange(0, 8, 0.002)
        points = start[:, None] + along[None, :, None] * np.column_stack([np.cos(angle), np.sin(angle)])[:, None]
        hit = OFFICE.look_up(OFFICE.occupied, points, False)
        expected = np.where(hit.any(1), along[hit.argmax(1)], 8.0)
        got = OFFICE.raycast(start, angle, 8.0)
        self.assertLess(np.quantile(np.abs(got - expected), 0.97), OFFICE.resolution)       # rays may clip a corner differently
        self.assertGreater((got >= expected - 0.0021).mean(), 0.99)                         # but never stop early

    def test_a_ray_that_leaves_the_map(self):
        grid = GridMap(np.zeros((10, 10), bool), 0.1)
        self.assertEqual(grid.raycast((0.5, 0.5), 0.0, 5.0)[0], 5.0)

    def test_ray_and_circle(self):
        got = ray_circle(np.zeros(2), np.array([0.0, np.pi, np.arcsin(0.5 / 3) - 1e-6, 0.5]), (3.0, 0.0), 0.5)
        np.testing.assert_allclose(got[[0, 1, 3]], [2.5, np.inf, np.inf])
        self.assertAlmostEqual(got[2], np.sqrt(9 - 0.25), places=2)                         # just touching

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "office.yaml"
            grid = GridMap(OFFICE.occupied, 0.05, (-3.0, 2.5), np.random.default_rng(0).random(OFFICE.shape) < 0.9)
            grid.occupied &= grid.known
            grid.save(path)
            back = GridMap.load(path)
            np.testing.assert_array_equal(back.occupied, grid.occupied)
            np.testing.assert_array_equal(back.known, grid.known)
            np.testing.assert_allclose(back.origin, (-3.0, 2.5))
            path.write_text("image: office.pgm\n")
            self.assertRaises(ValueError, GridMap.load, path)
            image = pathlib.Path(folder) / "x.pgm"
            image.write_bytes(b"P5\n# a comment\n3 2\n255\n" + bytes(range(6)))
            np.testing.assert_array_equal(read_pgm(image), [[0, 1, 2], [3, 4, 5]])
            for bad in (b"P2\n3 2\n255\n0 0", b"P5\n3 2\n255\n\0\0", b"P5\n3"):
                image.write_bytes(bad)
                self.assertRaises(ValueError, read_pgm, image)
        self.assertRaises(ValueError, GridMap, np.zeros(3), 0.1)
        self.assertRaises(ValueError, GridMap, np.zeros((3, 3)), 0)

    def test_free_poses_are_free(self):
        poses = OFFICE.free_poses(500, np.random.default_rng(0), 0.4)
        self.assertGreater(OFFICE.look_up(OFFICE.distance, poses[:, :2], 0).min(), 0.39)
        self.assertRaises(ValueError, GridMap(np.ones((4, 4), bool), 0.1).free_poses, 1, np.random.default_rng(0))


class World(unittest.TestCase):
    def test_odometry_drifts_but_not_wildly(self):
        sim = Simulator(empty_room(40, 40), (5, 5, 0.7), seed=1)
        start = sim.pose.copy()
        for _ in range(200):
            sim.step((0.6, 0.1))
        error = np.hypot(*(compose(start, sim.odometry) - sim.pose)[:2])
        self.assertGreater(error, 0.05)
        self.assertLess(error, 1.5)

    def test_limits_and_collision(self):
        sim = Simulator(empty_room(), (5, 4, 0))
        sim.step((99, 0))
        self.assertAlmostEqual(sim.speed[0], 0.1)                                           # 1 m/s^2 for 0.1 s
        for _ in range(100):
            sim.step((99, float("nan")))
        self.assertTrue(sim.collided)
        self.assertGreater(sim.pose[0], 9.5)
        self.assertLess(sim.pose[0], 10 - 0.05 - ROBOT_RADIUS + 0.05)

    def test_people_walk_and_stop_for_the_robot(self):
        person = Person([(1, 1), (5, 1)], 1.0)
        for _ in range(20):
            person.step(0.1, np.array([9, 9, 0.0]))
        np.testing.assert_allclose(person.position(), (3, 1))
        np.testing.assert_allclose(person.velocity, (1, 0))
        for _ in range(60):
            person.step(0.1, np.array([4.5, 1, 0.0]))
        self.assertGreater(4.5 - person.position()[0], 0.5)
        np.testing.assert_allclose(person.velocity, 0)

    def test_the_scan_sees_walls_and_people(self):
        sim = Simulator(empty_room(), (5, 4, 0.5), people=[Person([(7, 4), (7, 5)], 0.0)], beams=360)
        scan = sim.scan()
        world = wrap(scan.angles + 0.5)
        self.assertAlmostEqual(scan.ranges[np.abs(world).argmin()], 1.75, delta=0.1)        # the person
        self.assertAlmostEqual(np.median(scan.ranges[np.abs(wrap(world - np.pi)) < 0.05]), 4.95, delta=0.06)


class Localization(unittest.TestCase):
    def drive(self, localizer, seed, steps, moved_at=None, people=0):
        trip = make_trip(OFFICE, seed, people=people, boxes=0)
        sim, rng, errors = trip.simulator, np.random.default_rng(seed), []
        if localizer is None:
            localizer = Localizer(OFFICE, sim.pose, seed=seed)
        for step in range(steps):
            scan = sim.scan()
            clear = scan.ranges[np.abs(scan.angles) < 0.5].min() > 0.8
            sim.step((0.5, 0.0) if clear else (0.0, 1.2))
            if step == moved_at:
                sim.teleport(OFFICE.free_poses(1, rng, 0.5)[0])
            errors.append(np.hypot(*(localizer.update(sim.odometry, sim.scan()) - sim.pose)[:2]))
        return np.array(errors), localizer

    def test_tracks_to_a_few_centimetres(self):
        errors, localizer = self.drive(None, 1, 200, people=4)
        self.assertLess(np.median(errors[20:]), 0.04)
        self.assertLess(errors.max(), 0.25)
        self.assertTrue(localizer.localized())

    def test_finds_itself_anywhere(self):
        found = 0
        for seed in range(6):
            localizer = Localizer(OFFICE, None, seed=seed)
            self.assertFalse(localizer.localized())
            errors, localizer = self.drive(localizer, seed, 300)
            found += errors[-1] < 0.2
            self.assertLess(len(localizer.particles), 3000)                                # far fewer particles once it knows
        self.assertGreaterEqual(found, 5)

    def test_is_not_fooled_by_lookalike_rooms(self):
        """The first guess searches the map coarse to fine. Scattered guesses alone pick a wrong room about one time in three."""
        for seed in range(100, 110):
            trip = make_trip(OFFICE, seed, people=3)
            localizer = Localizer(OFFICE, None, seed=seed)
            pose = localizer.update(trip.simulator.odometry, trip.simulator.scan())
            for _ in range(15):
                trip.simulator.step((0.0, 1.0))
                pose = localizer.update(trip.simulator.odometry, trip.simulator.scan())
            self.assertLess(np.hypot(*(pose - trip.simulator.pose)[:2]), 0.2, seed)

    def test_the_estimate_is_one_place_and_not_an_average(self):
        localizer = Localizer(OFFICE, (3, 3, 0))
        localizer.particles = np.array([[2.0, 2.0, 0.5]] * 40 + [[12.0, 6.5, 3.1]] * 30 + [[12.1, 6.5, -3.1]] * 30)
        localizer.weights = np.full(100, 0.01)
        pose, spread = localizer._summary()
        np.testing.assert_allclose(pose[:2], (12.05, 6.5), atol=1e-9)
        self.assertAlmostEqual(abs(pose[2]), np.pi, places=6)                              # 3.1 and -3.1 are neighbours
        self.assertGreater(spread, 3)

    def test_one_scan_narrows_the_guesses(self):
        sim = Simulator(OFFICE, (3.0, 3.0, 0.3), seed=0)
        localizer = Localizer(OFFICE, (3.0, 3.0, 0.3), spread=(0.3, 0.3, 0.2))
        localizer.update(sim.odometry, sim.scan())
        self.assertLess(localizer.spread, 0.1)

    def test_nobody_stands_inside_a_wall(self):
        sim = Simulator(OFFICE, (3.0, 3.0, 0.3), seed=0)
        row, column = np.argwhere(OFFICE.occupied)[100]
        x, y = OFFICE.center(row, column)
        fit = Localizer(OFFICE, sim.pose).fit(np.array([[3.0, 3.0, 0.3], [x, y, 0.3]]), sim.scan())
        self.assertGreater(fit[0], fit[1] + 1)
        self.assertAlmostEqual(fit[1], np.log(0.15 * 0.2))

    def test_recovers_after_being_carried_away(self):
        with_, without = 0, 0
        for seed in range(5):
            errors, _ = self.drive(Localizer(OFFICE, make_trip(OFFICE, seed, 0, 0).start, seed=seed), seed, 350, moved_at=50)
            with_ += errors[-1] < 0.2
            errors, _ = self.drive(Localizer(OFFICE, make_trip(OFFICE, seed, 0, 0).start, seed=seed, options=LocalizerOptions(recovery=False)),
                                   seed, 350, moved_at=50)
            without += errors[-1] < 0.2
        self.assertGreaterEqual(with_, 4)
        self.assertLessEqual(without, 1)

    def test_explained_share(self):
        sim = Simulator(OFFICE, (3.0, 3.0, 0.3), seed=0)
        localizer = Localizer(OFFICE, sim.pose)
        self.assertGreater(localizer.explained(sim.pose, sim.scan()), 0.95)
        self.assertLess(localizer.explained(np.array([10.0, 6.3, 2.0]), sim.scan()), 0.5)

    def test_prediction_spreads_around_the_odometry_step(self):
        localizer = Localizer(empty_room(), (5, 4, 0.5), spread=(0, 0, 0))
        localizer._predict(np.array([0.5, 0.0, 0.2]))
        np.testing.assert_allclose(localizer.particles.mean(0), compose((5, 4, 0.5), (0.5, 0, 0.2)), atol=0.02)
        self.assertGreater(localizer.particles[:, 0].std(), 0.02)
        localizer = Localizer(empty_room(), (5, 4, 0.0), spread=(0, 0, 0))
        localizer._predict(np.array([-0.5, 0.0, 0.0]))                                     # backwards
        self.assertAlmostEqual(localizer.particles[:, 0].mean(), 4.5, delta=0.02)
        self.assertLess(np.abs(localizer.particles[:, 2]).max(), 1.0)

    def test_sampling_helpers(self):
        self.assertEqual(kld_count(1), 0)
        self.assertGreater(kld_count(50), kld_count(10))
        picks = systematic(np.array([0.5, 0.0, 0.25, 0.25]), 400, np.random.default_rng(0))
        np.testing.assert_allclose(np.bincount(picks, minlength=4), (200, 0, 100, 100), atol=1)
        self.assertEqual(len(systematic(np.array([1.0]), 0, np.random.default_rng(0))), 0)


class Perception(unittest.TestCase):
    def test_obstacles_appear_and_disappear(self):
        room = empty_room()
        box = (6.0, 3.8, 6.4, 4.4)
        sim = Simulator(room.with_boxes([box]), (3, 4, 0), seed=0)
        layer = ObstacleLayer(room)
        for _ in range(3):
            layer.update(sim.pose, sim.scan())
        seen = layer.combined()
        self.assertLess(seen.look_up(seen.distance, np.array([6.0, 4.1]), 9), 0.15)
        self.assertGreater(seen.look_up(seen.distance, np.array([4.5, 4.1]), 0), 1.0)
        sim.world = room                                                                    # somebody takes the box away
        for _ in range(8):
            layer.update(sim.pose, sim.scan())
        seen = layer.combined()
        self.assertGreater(seen.look_up(seen.distance, np.array([6.0, 4.1]), 0), 1.0)

    def test_tracks_a_walking_person(self):
        room = empty_room()
        person = Person([(6, 1), (6, 7)], 0.8)
        sim = Simulator(room, (3, 4, 1.0), people=[person], seed=0)
        tracker = PeopleTracker(room)
        for _ in range(40):
            sim.step((0, 0))
            people = tracker.update(sim.pose, sim.scan())
        self.assertEqual(len(people), 1)
        self.assertLess(np.linalg.norm(people[0, :2] - person.position()), 0.12)
        np.testing.assert_allclose(people[0, 2:], (0, 0.8), atol=0.25)

    def test_boxes_are_not_people_and_walls_are_not_seen_at_all(self):
        room = empty_room()
        sim = Simulator(room.with_boxes([(6.0, 3.8, 6.4, 4.2)]), (3, 4, 0), seed=0)
        tracker = PeopleTracker(room)
        for _ in range(60):
            sim.step((0, 0.3))
            people = tracker.update(sim.pose, sim.scan())
        self.assertEqual(len(people), 0)
        self.assertLessEqual(len(tracker.tracks), 2)

    def test_a_person_across_the_first_and_last_beam_counts_once(self):
        room = empty_room()
        sim = Simulator(room, (5, 4, 0), people=[Person([(3.5, 4), (3.5, 4.1)], 0.0)], seed=0)       # straight behind
        self.assertEqual(len(PeopleTracker(room).detections(sim.pose, sim.scan())), 1)


class Planning(unittest.TestCase):
    def test_straight_line_cost_in_the_open(self):
        field = GoalField(empty_room(20, 20), (10, 10))
        self.assertAlmostEqual(float(field.at(np.array([[15.0, 10.0]]))[0]), 5.0, delta=0.1)
        self.assertAlmostEqual(float(field.at(np.array([[13.0, 13.0]]))[0]), 3 * np.sqrt(2), delta=0.1)

    def test_paths_avoid_obstacles_and_get_there(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            start, goal = OFFICE.free_poses(2, rng, 0.45)
            path = GoalField(OFFICE, goal).path(start)
            self.assertLess(np.linalg.norm(path[0] - start[:2]), 0.05)
            np.testing.assert_allclose(path[-1], goal[:2])
            self.assertGreater(OFFICE.look_up(OFFICE.distance, path[:-1], 0).min(), ROBOT_RADIUS)
            self.assertLess(np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 0.12)

    def test_remaining_cost_matches_a_plain_search(self):
        import heapq

        cells = np.random.default_rng(2).random((25, 25)) < 0.15
        cells[12, 12] = False
        grid = GridMap(cells, 1.0)
        field = GoalField(grid, (12.5, 12.5), radius=0.0, comfort=1e-9)
        free = grid.distance > 0.5
        best, queue = {(12, 12): 0.0}, [(0.0, (12, 12))]
        while queue:
            cost, (r, c) = heapq.heappop(queue)
            if cost > best[r, c]:
                continue
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (r + dr, c + dc)
                    if (dr or dc) and 0 <= n[0] < 25 and 0 <= n[1] < 25 and free[n] and free[r, n[1]] and free[n[0], c]:
                        if cost + np.hypot(dr, dc) < best.get(n, np.inf) - 1e-12:
                            best[n] = cost + np.hypot(dr, dc)
                            heapq.heappush(queue, (best[n], n))
        expected = np.full((25, 25), np.inf)
        for cell, cost in best.items():
            expected[cell] = cost
        np.testing.assert_allclose(field.cost, expected, atol=1e-9)

    def test_impossible_goals(self):
        self.assertRaises(ValueError, GoalField, OFFICE, (99, 99))
        self.assertFalse(GoalField(OFFICE, (0.05, 0.05)).reachable)
        walled = empty_room().with_boxes([(5, 0, 5.2, 8)])
        self.assertIsNone(GoalField(walled, (8, 4)).path((2, 4)))


class Control(unittest.TestCase):
    def test_rollout_matches_the_simulator(self):
        mppi = Mppi()
        commands = np.zeros((1, mppi.options.steps, 2))
        commands[0] = (0.7, 0.8)
        states = mppi.rollout(np.array([1.0, 2.0, 0.5]), np.array([0.2, 0.0]), commands)
        sim = Simulator(empty_room(), (1.0, 2.0, 0.5))
        sim.rng = type("NoNoise", (), {"normal": staticmethod(lambda mean, sigma: 0.0)})()
        sim.speed = np.array([0.2, 0.0])
        for k in range(mppi.options.steps):
            sim.step((0.7, 0.8))
            np.testing.assert_allclose(states[0, k, :2], sim.pose[:2], atol=2e-3)
            self.assertAlmostEqual(float(wrap(states[0, k, 2] - sim.pose[2])), 0.0, places=9)

    def command(self, people, predict=True, steps=8, pose=(3.0, 4.0, 0.0), speed=(0.6, 0.0)):
        room = empty_room()
        field, mppi = GoalField(room, (9, 4)), Mppi(MppiOptions(predict_people=predict), seed=0)
        for _ in range(steps):
            mppi.command(np.array(pose), np.array(speed), field, room, np.array(people, float).reshape(-1, 4))
        return mppi.command(np.array(pose), np.array(speed), field, room, np.array(people, float).reshape(-1, 4))

    def test_drives_at_the_goal_and_turns_round_rather_than_reverse(self):
        self.assertGreater(self.command([])[0], 0.5)
        room = empty_room()
        sim, field, mppi = Simulator(room, (3.0, 4.0, np.pi - 0.2), seed=0), GoalField(room, (9, 4)), Mppi(seed=0)
        for _ in range(50):                                                                # starts with its back to the goal
            sim.step(mppi.command(sim.pose, sim.speed, field, room))
        self.assertLess(abs(sim.pose[2]), 0.5)
        self.assertGreater(sim.speed[0], 0.4)
        self.assertGreater(sim.pose[0], 3.5)

    def test_facing_away_and_driving_backwards_cost_extra(self):
        room, mppi = empty_room(), Mppi()
        field, steps = GoalField(room, (9, 4)), mppi.options.steps
        states = np.tile([3.0, 4.0, 0.0], (2, steps, 1))
        states[1, :, 2] = np.pi
        still = np.zeros((2, steps, 2))
        towards, away = mppi.cost(states, still, np.array([3.0, 4.0, 0.0]), field, room, np.zeros((0, 4)))
        self.assertAlmostEqual(away - towards, 2 * mppi.options.facing, delta=0.1)
        forwards, backwards = mppi.cost(states[[0, 0]], np.stack([still[0] + [0.2, 0], still[0] - [0.2, 0]]), np.array([3.0, 4.0, 0.0]), field, room,
                                        np.zeros((0, 4)))
        self.assertAlmostEqual(backwards - forwards, mppi.options.reverse, places=6)

    def test_does_not_drive_at_a_person_who_may_stop(self):
        """Someone right ahead, walking away sideways: do not count on them being gone."""
        v, _ = self.command([[3.75, 4.0, 0.0, 0.9]])
        self.assertLess(v, 0.35)

    def test_yields_to_someone_about_to_cross(self):
        crossing = [[4.6, 2.7, 0.0, 0.8]]
        self.assertLess(self.command(crossing)[0], self.command(crossing, predict=False)[0] - 0.05)

    def test_moves_away_from_someone_already_too_close(self):
        v, _ = self.command([[2.47, 4.0, 0.0, 0.0]], speed=(0.0, 0.0))                     # 3 cm behind the robot
        self.assertGreater(v, 0.1)

    def test_pure_pursuit(self):
        path = np.column_stack([np.linspace(0, 5, 101), np.zeros(101)])
        v, w = pure_pursuit(np.array([0.0, 0.0, 0.0]), path)
        self.assertGreater(v, 0.5)
        self.assertAlmostEqual(w, 0.0, places=6)
        self.assertLess(pure_pursuit(np.array([1.0, 0.3, 0.0]), path)[1], -0.2)             # left of the path: steer right
        v, w = pure_pursuit(np.array([1.0, 0.0, np.pi]), path)
        self.assertEqual(v, 0.0)
        self.assertGreater(abs(w), 1.0)

    def test_bug2_goes_round_a_wall(self):
        world = empty_room().with_boxes([(4.5, 2.0, 5.0, 6.0)])
        sim = Simulator(world, (2, 4.1, 0), seed=0, beams=360)
        bug = Bug2(sim.pose, (8, 4.1))
        while sim.time < 90 and np.linalg.norm(sim.pose[:2] - bug.goal) > 0.3:
            sim.step(bug.command(sim.pose, sim.scan()))
        self.assertLess(np.linalg.norm(sim.pose[:2] - bug.goal), 0.3)
        self.assertFalse(sim.collided)


class WholeSystem(unittest.TestCase):
    def trips(self, seeds, people=5, boxes=3, **options):
        results = []
        for seed in seeds:
            trip = make_trip(OFFICE, seed, people=people, boxes=boxes)
            navigator = Navigator(OFFICE, trip.start, seed, NavigatorOptions(**options))
            navigator.go_to(trip.goal)
            results.append(run_trip(trip, lambda sim, scan: navigator.step(sim.odometry, scan))["result"])
        return results

    def test_arrives_among_people(self):
        self.assertEqual(self.trips(range(6)), ["arrived"] * 6)

    def test_pure_pursuit_arrives_when_nobody_is_around(self):
        self.assertEqual(self.trips(range(3), people=0, controller="pursuit"), ["arrived"] * 3)

    def test_pure_pursuit_stops_for_something_right_ahead(self):
        for obstacle, moves in (([], True), ([(3.45, 3.8, 3.6, 4.2)], False)):
            sim = Simulator(empty_room().with_boxes(obstacle), (3, 4, 0), seed=0)
            navigator = Navigator(empty_room(), sim.pose, options=NavigatorOptions(controller="pursuit"))
            navigator.go_to((8, 4))
            self.assertEqual(navigator.step(sim.odometry, sim.scan())[0] > 0.3, moves)

    def test_trips_are_repeatable(self):
        def end():
            trip = make_trip(OFFICE, 7)
            navigator = Navigator(OFFICE, trip.start, 7)
            navigator.go_to(trip.goal)
            run_trip(trip, lambda sim, scan: navigator.step(sim.odometry, scan), limit=6.0)
            return trip.simulator.pose
        np.testing.assert_array_equal(end(), end())

    def test_an_unreachable_goal_is_reported_and_the_robot_stays_safe(self):
        grid = empty_room().with_boxes([(5, 0, 5.2, 8)])
        sim = Simulator(grid, (2, 4, 0))
        navigator = Navigator(grid, sim.pose)
        navigator.go_to((8, 4))
        for _ in range(50):
            sim.step(navigator.step(sim.odometry, sim.scan()))
        self.assertEqual(navigator.status, "no way through")
        self.assertFalse(sim.collided)

    def test_a_blocked_doorway_is_not_the_end(self):
        """The only door is blocked by something new. Keep a plan on the bare map and wait there: it may clear."""
        grid = empty_room().with_boxes([(5, 0, 5.2, 3.5), (5, 4.5, 5.2, 8)])
        sim = Simulator(grid.with_boxes([(5, 3.4, 5.3, 4.6)]), (2, 4, 0), seed=0)
        navigator = Navigator(grid, sim.pose)
        navigator.go_to((8, 4))
        for _ in range(120):
            sim.step(navigator.step(sim.odometry, sim.scan()))
        self.assertEqual(navigator.status, "driving")
        self.assertFalse(sim.collided)
        sim.world = grid                                                                    # somebody clears the door
        for _ in range(400):
            sim.step(navigator.step(sim.odometry, sim.scan()))
        self.assertEqual(navigator.status, "arrived")
        self.assertFalse(sim.collided)

    def test_stays_put_without_a_goal(self):
        sim = Simulator(OFFICE, (3, 3, 0))
        navigator = Navigator(OFFICE, sim.pose)
        for _ in range(10):
            sim.step(navigator.step(sim.odometry, sim.scan()))
        np.testing.assert_allclose(sim.pose, (3, 3, 0))

    def test_speed_stays_within_limits(self):
        trip = make_trip(OFFICE, 2)
        navigator = Navigator(OFFICE, trip.start, 2)
        navigator.go_to(trip.goal)
        for _ in range(100):
            v, w = navigator.step(trip.simulator.odometry, trip.simulator.scan())
            self.assertLessEqual(abs(v), MAX_SPEED + 1e-9)
            trip.simulator.step((v, w))


if __name__ == "__main__":
    unittest.main()

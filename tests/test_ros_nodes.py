"""The ROS nodes against a fake ROS. CI also runs them in a real ROS 2 container."""

import pathlib
import sys
import unittest

import numpy as np

from navcore.geometry import compose
from navcore.gridmap import office_map

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "ros2" / "navstack_ros"))

if "rclpy" not in sys.modules:
    from . import fake_ros

    fake_ros.install()
else:                                                                                  # pragma: no cover
    raise unittest.SkipTest("a real ROS is loaded")

from navstack_ros import convert  # noqa: E402
from navstack_ros.navigator_node import NavigatorNode  # noqa: E402
from navstack_ros.simulator_node import SimulatorNode  # noqa: E402

M = fake_ros.MESSAGES


class Convert(unittest.TestCase):
    def test_heading(self):
        q = M["Quaternion"]()
        for yaw in (0.0, 1.0, -2.5, 3.1):
            convert.set_yaw(q, yaw)
            self.assertAlmostEqual(convert.yaw_of(q), yaw)

    def test_scan(self):
        scan = M["LaserScan"](angle_min=-1.0, angle_increment=0.5, range_min=0.1, range_max=8.0,
                              ranges=[1.0, float("inf"), float("nan"), 0.05, 9.0])
        core = convert.scan_to_core(scan, mount_yaw=0.25)
        np.testing.assert_allclose(core.ranges, [1, 8, 8, 8, 8])
        np.testing.assert_allclose(core.angles, [-0.75, -0.25, 0.25, 0.75, 1.25])
        self.assertEqual(len(core.points()), 1)

    def test_map_round_trip(self):
        grid, message = office_map(), M["OccupancyGrid"]()
        grid.known[:10] = False
        grid.occupied[:10] = False
        convert.fill_map(message, grid)
        back = convert.map_to_core(message)
        np.testing.assert_array_equal(back.occupied, grid.occupied)
        np.testing.assert_array_equal(back.known, grid.known)
        convert.set_yaw(message.info.origin.orientation, 0.5)
        self.assertRaises(ValueError, convert.map_to_core, message)


class Nodes(unittest.TestCase):
    def start(self, **parameters):
        fake_ros.BUS.__init__()
        self.bus = fake_ros.BUS
        self.bus.parameters = {tuple(k.split("__")): v for k, v in parameters.items()}
        self.heard = {}
        for topic, kind in (("cmd_vel", "Twist"), ("estimated_pose", "PoseStamped"), ("tf", "TransformStamped"), ("plan", "Path"),
                            ("particle_cloud", "PoseArray"), ("odom", "Odometry")):
            self.bus.topics.setdefault(topic, []).append((M[kind], lambda m, topic=topic: self.heard.setdefault(topic, []).append(m)))

    def send_pose(self, topic, values, frame="map"):
        stamped = topic == "goal_pose"
        message = M["PoseStamped" if stamped else "PoseWithCovarianceStamped"]()
        message.header.frame_id = frame
        convert.fill_pose(message.pose if stamped else message.pose.pose, values)
        for _, callback in self.bus.topics[topic]:
            callback(message)

    def test_drives_to_the_goal_through_topics_alone(self):
        self.start(simulator__seed=3)
        simulator = SimulatorNode()                                                    # first, so the latched map has to wait for the navigator
        navigator = NavigatorNode()
        self.bus.spin(0.3)
        self.send_pose("initialpose", simulator.simulator.pose)
        self.send_pose("goal_pose", simulator.suggested_goal)
        self.bus.spin(40)
        self.assertEqual(navigator.navigator.status, "arrived")
        self.assertFalse(simulator.simulator.collided)
        self.assertLess(np.linalg.norm(simulator.simulator.pose[:2] - simulator.suggested_goal[:2]), 0.3)
        self.assertGreater(len(self.heard["plan"][5].poses), 5)
        self.assertGreater(len(self.heard["particle_cloud"][-1].poses), 100)

        # map -> odom -> base_link must give the same pose as the estimate itself
        pose = lambda t: np.array([t.translation.x, t.translation.y, convert.yaw_of(t.rotation)])          # noqa: E731
        to_odom = [t for t in self.heard["tf"] if t.header.frame_id == "map"][-1]
        estimate = convert.pose_to_array(self.heard["estimated_pose"][-1].pose)
        np.testing.assert_allclose(compose(pose(to_odom.transform), navigator.odometry), estimate, atol=1e-9)
        self.assertEqual({(t.header.frame_id, t.child_frame_id) for t in self.heard["tf"]},
                         {("map", "odom"), ("odom", "base_link"), ("base_link", "laser")})

    def test_finds_itself_without_an_initial_pose(self):
        self.start(simulator__seed=4, simulator__people=0)
        simulator, navigator = SimulatorNode(), NavigatorNode()
        self.bus.spin(0.3)
        self.send_pose("goal_pose", simulator.suggested_goal)
        self.bus.spin(90)
        self.assertEqual(navigator.navigator.status, "arrived")
        self.assertLess(np.linalg.norm(simulator.simulator.pose[:2] - simulator.suggested_goal[:2]), 0.3)

    def test_stops_when_the_laser_goes_quiet(self):
        self.start(simulator__seed=3, simulator__people=0)
        simulator = SimulatorNode()
        NavigatorNode()
        self.bus.spin(0.3)
        self.send_pose("initialpose", simulator.simulator.pose)
        self.send_pose("goal_pose", simulator.suggested_goal)
        self.bus.spin(4)
        self.assertGreater(max(c.linear.x for c in self.heard["cmd_vel"][-10:]), 0.3)
        simulator.scan.publish = lambda message: None
        self.bus.spin(1.0)
        self.assertTrue(all(c.linear.x == 0 and c.angular.z == 0 for c in self.heard["cmd_vel"][-4:]))
        self.bus.spin(2.0)
        self.assertEqual(simulator.simulator.speed[0], 0.0)

    def test_does_nothing_before_the_map_arrives_and_refuses_a_goal_in_another_frame(self):
        self.start()
        node = NavigatorNode()
        self.bus.spin(0.5)
        self.assertTrue(all(c.linear.x == 0 for c in self.heard["cmd_vel"]))
        self.send_pose("goal_pose", (1.0, 1.0, 0.0), frame="odom")
        self.assertIsNone(node.waiting_goal)
        self.assertEqual(self.bus.log[-1][0], "error")

    def test_the_simulated_base_stops_when_commands_stop(self):
        self.start(simulator__people=0)
        node = SimulatorNode()
        node.on_command(M["Twist"](linear=M["Vector3"](x=0.3)))
        self.bus.spin(0.4)
        self.assertGreater(node.simulator.speed[0], 0.2)
        self.bus.spin(2)
        self.assertEqual(node.simulator.speed[0], 0.0)


if __name__ == "__main__":
    unittest.main()

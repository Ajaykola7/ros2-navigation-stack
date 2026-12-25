"""Drives the robot to a goal.

Subscribes: /map (latched), /scan, /odom, /goal_pose, /initialpose
Publishes:  /cmd_vel, /plan, /particle_cloud, /estimated_pose, and the transform map -> odom
"""

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, PoseWithCovarianceStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from navcore.geometry import compose, relative
from navcore.localization import Localizer
from navcore.navigator import Navigator, NavigatorOptions

from .convert import fill_pose, map_to_core, pose_to_array, scan_to_core, set_yaw


class NavigatorNode(Node):
    def __init__(self):
        super().__init__("navigator")
        self.rate = self.declare_parameter("rate", 10.0).value
        self.controller = self.declare_parameter("controller", "mppi").value
        self.predict_people = self.declare_parameter("predict_people", True).value
        self.max_age = self.declare_parameter("max_sensor_age", 0.5).value
        self.mount_yaw = self.declare_parameter("laser_yaw", 0.0).value
        self.map_frame = self.declare_parameter("map_frame", "map").value
        self.odom_frame = self.declare_parameter("odom_frame", "odom").value

        self.navigator = self.scan = self.odometry = None
        self.scan_time = self.odom_time = None
        self.waiting_goal = self.waiting_pose = None
        self.last_status = ""
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "map", self.on_map, latched)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self.on_odometry, 10)
        self.create_subscription(PoseStamped, "goal_pose", self.on_goal, 10)
        self.create_subscription(PoseWithCovarianceStamped, "initialpose", self.on_initial_pose, 10)
        self.command = self.create_publisher(Twist, "cmd_vel", 10)
        self.plan = self.create_publisher(Path, "plan", 1)
        self.cloud = self.create_publisher(PoseArray, "particle_cloud", 1)
        self.estimate = self.create_publisher(PoseStamped, "estimated_pose", 10)
        self.transforms = TransformBroadcaster(self)
        self.create_timer(1.0 / self.rate, self.tick)

    # ---- inputs --------------------------------------------------------------

    def on_map(self, message):
        try:
            grid = map_to_core(message)
        except ValueError as error:
            self.get_logger().error(f"cannot use this map: {error}")
            return
        options = NavigatorOptions(controller=self.controller, predict_people=self.predict_people)
        self.navigator = Navigator(grid, self.waiting_pose, options=options, dt=1.0 / self.rate)
        if self.waiting_goal is not None:
            self.navigator.go_to(self.waiting_goal)
        self.get_logger().info(f"map of {grid.shape[1]} x {grid.shape[0]} cells received")

    def on_scan(self, message):
        self.scan, self.scan_time = scan_to_core(message, self.mount_yaw), self.get_clock().now()

    def on_odometry(self, message):
        self.odometry, self.odom_time = pose_to_array(message.pose.pose), self.get_clock().now()

    def on_goal(self, message):
        if message.header.frame_id not in ("", self.map_frame):
            self.get_logger().error(f"the goal must be in the {self.map_frame} frame, not {message.header.frame_id}")
            return
        self.waiting_goal = pose_to_array(message.pose)
        if self.navigator is not None:
            self.navigator.go_to(self.waiting_goal)

    def on_initial_pose(self, message):
        self.waiting_pose = pose_to_array(message.pose.pose)
        if self.navigator is not None:
            self.navigator.localizer = Localizer(self.navigator.grid, self.waiting_pose)

    # ---- the control cycle ---------------------------------------------------

    def fresh(self):
        """Both sensors have reported recently. Driving on old data is how robots hit things."""
        now = self.get_clock().now()
        return all(t is not None and (now - t).nanoseconds * 1e-9 < self.max_age for t in (self.scan_time, self.odom_time))

    def tick(self):
        if self.navigator is None or not self.fresh():
            self.command.publish(Twist())                          # stop
            return
        try:
            speed, turn = self.navigator.step(self.odometry, self.scan)
        except Exception:
            self.command.publish(Twist())
            raise
        message = Twist()
        message.linear.x, message.angular.z = float(speed), float(turn)
        self.command.publish(message)
        if self.navigator.status != self.last_status:
            self.last_status = self.navigator.status
            self.get_logger().info(self.last_status)
        self.publish_state()

    def publish_state(self):
        stamp, pose = self.get_clock().now().to_msg(), self.navigator.pose
        estimate = PoseStamped()
        estimate.header.stamp, estimate.header.frame_id = stamp, self.map_frame
        fill_pose(estimate.pose, pose)
        self.estimate.publish(estimate)

        offset = compose(pose, relative(self.odometry, np.zeros(3)))          # where odometry's origin lies on the map
        transform = TransformStamped()
        transform.header.stamp, transform.header.frame_id, transform.child_frame_id = stamp, self.map_frame, self.odom_frame
        transform.transform.translation.x, transform.transform.translation.y = float(offset[0]), float(offset[1])
        set_yaw(transform.transform.rotation, float(offset[2]))
        self.transforms.sendTransform(transform)

        cloud = PoseArray()
        cloud.header = estimate.header
        particles = self.navigator.localizer.particles
        for values in particles[:: max(1, len(particles) // 300)]:
            arrow = Pose()
            fill_pose(arrow, values)
            cloud.poses.append(arrow)
        self.cloud.publish(cloud)

        if self.navigator.path is not None:
            path = Path()
            path.header = estimate.header
            for x, y in self.navigator.path[::4]:
                point = PoseStamped()
                point.header = estimate.header
                fill_pose(point.pose, (x, y, 0.0))
                path.poses.append(point)
            self.plan.publish(path)

    def stop(self):
        self.command.publish(Twist())


def main():
    rclpy.init()
    node = NavigatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

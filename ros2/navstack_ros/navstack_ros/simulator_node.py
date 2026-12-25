"""A light 2D simulator, so that the navigator can be tried without Gazebo.

Subscribes: /cmd_vel
Publishes:  /map (latched), /scan, /odom, /true_pose, and the transforms odom -> base_link -> laser
"""

import math

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformBroadcaster

from navcore.gridmap import GridMap, office_map
from navcore.scenarios import make_trip

from .convert import fill_map, fill_pose, set_yaw


class SimulatorNode(Node):
    def __init__(self):
        super().__init__("simulator")
        path = self.declare_parameter("map", "").value
        seed = self.declare_parameter("seed", 3).value
        people = self.declare_parameter("people", 5).value
        boxes = self.declare_parameter("boxes", 3).value
        grid = GridMap.load(path) if path else office_map()
        trip = make_trip(grid, seed, people=people, boxes=boxes)
        self.simulator, self.suggested_goal = trip.simulator, trip.goal
        self.wanted, self.heard = (0.0, 0.0), self.get_clock().now()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = self.create_publisher(OccupancyGrid, "map", latched)
        self.scan = self.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        self.odometry = self.create_publisher(Odometry, "odom", 10)
        self.truth = self.create_publisher(PoseStamped, "true_pose", 10)
        self.transforms = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_command, 10)

        message = OccupancyGrid()                                  # the map without the boxes: the robot has to find those itself
        message.header.frame_id, message.header.stamp = "map", self.get_clock().now().to_msg()
        fill_map(message, grid)
        self.map.publish(message)
        self.create_timer(self.simulator.dt, self.tick)
        x, y = trip.goal[:2]
        self.get_logger().info(f"started at {trip.start.round(2).tolist()}; a goal to try: {x:.2f}, {y:.2f}")

    def on_command(self, message):
        self.wanted, self.heard = (message.linear.x, message.angular.z), self.get_clock().now()

    def tick(self):
        if (self.get_clock().now() - self.heard).nanoseconds > 5e8:
            self.wanted = (0.0, 0.0)                               # like a real base, stop when the commands stop
        sim = self.simulator
        sim.step(self.wanted)
        stamp = self.get_clock().now().to_msg()

        odometry = Odometry()
        odometry.header.stamp, odometry.header.frame_id, odometry.child_frame_id = stamp, "odom", "base_link"
        fill_pose(odometry.pose.pose, sim.odometry)
        odometry.twist.twist.linear.x, odometry.twist.twist.angular.z = float(sim.speed[0]), float(sim.speed[1])
        self.odometry.publish(odometry)

        base, laser = TransformStamped(), TransformStamped()
        base.header.stamp, base.header.frame_id, base.child_frame_id = stamp, "odom", "base_link"
        base.transform.translation.x, base.transform.translation.y = float(sim.odometry[0]), float(sim.odometry[1])
        set_yaw(base.transform.rotation, float(sim.odometry[2]))
        laser.header.stamp, laser.header.frame_id, laser.child_frame_id = stamp, "base_link", "laser"
        laser.transform.rotation.w = 1.0
        self.transforms.sendTransform([base, laser])

        measured = sim.scan()
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, "laser"
        scan.angle_min = float(measured.angles[0])
        scan.angle_increment = float(measured.angles[1] - measured.angles[0])
        scan.angle_max = float(measured.angles[-1])
        scan.range_min, scan.range_max = 0.02, float(measured.max_range)
        scan.ranges = [float(r) if r < measured.max_range else math.inf for r in measured.ranges]
        self.scan.publish(scan)

        truth = PoseStamped()
        truth.header.stamp, truth.header.frame_id = stamp, "map"
        fill_pose(truth.pose, sim.pose)
        self.truth.publish(truth)


def main():
    rclpy.init()
    node = SimulatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

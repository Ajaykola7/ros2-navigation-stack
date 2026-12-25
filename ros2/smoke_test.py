"""Run the launch file in a real ROS 2 and check that the robot gets to its goal. Used by CI.

    source /opt/ros/<distro>/setup.bash && source install/setup.bash && python3 ros2/smoke_test.py
"""

import math
import os
import signal
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped

from navcore.gridmap import office_map
from navcore.scenarios import make_trip

SEED, PEOPLE = 3, 5
LIMIT = 180.0                                                      # seconds, generous for a slow CI machine


def main():
    goal = make_trip(office_map(), SEED, people=PEOPLE, boxes=3).goal
    rclpy.init()
    node = rclpy.create_node("smoke_test")
    latest = {}
    node.create_subscription(PoseStamped, "true_pose", lambda m: latest.update(true=m.pose), 10)
    node.create_subscription(PoseStamped, "estimated_pose", lambda m: latest.update(estimate=m.pose), 10)
    start_pose = node.create_publisher(PoseWithCovarianceStamped, "initialpose", 10)
    send_goal = node.create_publisher(PoseStamped, "goal_pose", 10)
    launch = subprocess.Popen(["ros2", "launch", "navstack_ros", "demo.launch.py", f"seed:={SEED}", f"people:={PEOPLE}"], start_new_session=True)
    try:
        begin, sent = time.monotonic(), False
        while time.monotonic() - begin < LIMIT:
            rclpy.spin_once(node, timeout_sec=0.1)
            if launch.poll() is not None:
                sys.exit("the launch file stopped")
            if not sent and "estimate" in latest and "true" in latest and send_goal.get_subscription_count():
                where = PoseWithCovarianceStamped()
                where.header.frame_id = "map"
                where.pose.pose = latest["true"]
                start_pose.publish(where)
                target = PoseStamped()
                target.header.frame_id = "map"
                target.pose.position.x, target.pose.position.y, target.pose.orientation.w = float(goal[0]), float(goal[1]), 1.0
                send_goal.publish(target)
                sent = True
            if sent:
                left = math.hypot(latest["true"].position.x - goal[0], latest["true"].position.y - goal[1])
                if left < 0.3:
                    off = math.hypot(latest["true"].position.x - latest["estimate"].position.x, latest["true"].position.y - latest["estimate"].position.y)
                    print(f"arrived after {time.monotonic() - begin:.0f} s, {left:.2f} m from the goal; position estimate off by {100 * off:.0f} cm")
                    return
        sys.exit(f"did not arrive within {LIMIT:.0f} s; heard from {sorted(latest)}")
    finally:
        if launch.poll() is None:
            os.killpg(launch.pid, signal.SIGINT)
            launch.wait(20)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

"""Between ROS messages and the plain arrays navcore works with."""

import numpy as np

from navcore.gridmap import GridMap
from navcore.simulator import Scan


def yaw_of(q):
    """Heading of a quaternion."""
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def set_yaw(q, yaw):
    q.x, q.y, q.z, q.w = 0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2))


def pose_to_array(pose):
    return np.array([pose.position.x, pose.position.y, yaw_of(pose.orientation)])


def fill_pose(pose, values):
    pose.position.x, pose.position.y, pose.position.z = float(values[0]), float(values[1]), 0.0
    set_yaw(pose.orientation, float(values[2]))


def scan_to_core(message, mount_yaw=0.0):
    """A LaserScan as a navcore Scan. Invalid readings become "nothing seen"; angles are turned into the robot's frame."""
    ranges = np.asarray(message.ranges, float)
    limit = float(message.range_max)
    bad = ~np.isfinite(ranges) | (ranges < message.range_min) | (ranges > limit)
    angles = message.angle_min + np.arange(len(ranges)) * message.angle_increment + mount_yaw
    return Scan(np.where(bad, limit, ranges), angles, limit)


def map_to_core(message):
    """An OccupancyGrid as a navcore GridMap."""
    info = message.info
    if abs(yaw_of(info.origin.orientation)) > 1e-6:
        raise ValueError("rotated maps are not supported")
    cells = np.asarray(message.data, np.int16).reshape(info.height, info.width)
    return GridMap(cells > 65, info.resolution, (info.origin.position.x, info.origin.position.y), cells >= 0)


def fill_map(message, grid):
    """Write a GridMap into an OccupancyGrid."""
    message.info.resolution = grid.resolution
    message.info.height, message.info.width = grid.shape
    message.info.origin.position.x, message.info.origin.position.y = float(grid.origin[0]), float(grid.origin[1])
    set_yaw(message.info.origin.orientation, 0.0)
    message.data = np.where(grid.occupied, 100, np.where(grid.known, 0, -1)).astype(np.int8).ravel().tolist()

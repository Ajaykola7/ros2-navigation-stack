"""A stand-in for the few parts of ROS 2 the nodes use, so their logic can be tested where ROS is not installed.

Messages are strict: an unknown field or a wrong type raises, as in real ROS.
Everything runs in one thread on a clock the test moves forward.
"""

import sys
import types

import numpy as np

BUS = None


class Bus:
    def __init__(self):
        self.now, self.nodes, self.topics, self.latched, self.parameters, self.log = 0, [], {}, {}, {}, []

    def spin(self, seconds):
        """Advance the clock and fire every timer that comes due."""
        end = self.now + int(seconds * 1e9)
        while True:
            due = [t for n in self.nodes for t in n.timers if t["next"] <= end]
            if not due:
                break
            timer = min(due, key=lambda t: t["next"])
            self.now = max(self.now, timer["next"])
            timer["next"] += timer["period"]
            timer["callback"]()
        self.now = end


class Time:
    def __init__(self, nanoseconds):
        self.nanoseconds = nanoseconds

    def __sub__(self, other):
        return Time(self.nanoseconds - other.nanoseconds)

    def to_msg(self):
        return MESSAGES["Time"](sec=self.nanoseconds // 10 ** 9, nanosec=self.nanoseconds % 10 ** 9)


class Publisher:
    def __init__(self, kind, topic, latched):
        self.kind, self.topic, self.latched = kind, topic, latched

    def publish(self, message):
        if type(message) is not self.kind:
            raise TypeError(f"{self.topic} expects {self.kind.__name__}, got {type(message).__name__}")
        if self.latched:
            BUS.latched[self.topic] = message
        for kind, callback in BUS.topics.get(self.topic, []):
            if kind is not self.kind:
                raise TypeError(f"{self.topic}: publisher and subscriber disagree on the type")
            callback(message)


class Node:
    def __init__(self, name):
        self.name, self.timers = name, []
        BUS.nodes.append(self)

    def declare_parameter(self, name, default):
        value = BUS.parameters.get((self.name, name), default)
        if type(value) is not type(default):
            raise TypeError(f"parameter {name} must be {type(default).__name__}")
        return types.SimpleNamespace(value=value)

    def create_publisher(self, kind, topic, qos):
        return Publisher(kind, topic, getattr(qos, "durability", None) == "transient_local")

    def create_subscription(self, kind, topic, callback, qos):
        BUS.topics.setdefault(topic, []).append((kind, callback))
        if getattr(qos, "durability", None) == "transient_local" and topic in BUS.latched:
            callback(BUS.latched[topic])

    def create_timer(self, period, callback):
        self.timers.append({"next": BUS.now + int(period * 1e9), "period": int(period * 1e9), "callback": callback})

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: Time(BUS.now))

    def get_logger(self):
        return types.SimpleNamespace(**{level: (lambda text, level=level: BUS.log.append((level, self.name, text))) for level in ("info", "warning", "error")})


class TransformBroadcaster:
    def __init__(self, node):
        self.out = Publisher(MESSAGES["TransformStamped"], "tf", False)

    def sendTransform(self, transforms):
        for t in transforms if isinstance(transforms, list) else [transforms]:
            self.out.publish(t)


class QoSProfile:
    def __init__(self, depth=10, durability="volatile"):
        self.depth, self.durability = depth, durability


MESSAGES = {}


def message(name, **fields):
    """Define a message type. A field is a Python type, a default value, or the name of another message."""
    def initial(kind):
        return MESSAGES[kind]() if isinstance(kind, str) and kind in MESSAGES else [] if kind is list else kind() if isinstance(kind, type) else kind

    def __init__(self, **values):
        for field, kind in fields.items():
            object.__setattr__(self, field, initial(kind))
        for field, value in values.items():
            setattr(self, field, value)

    def __setattr__(self, field, value):
        if field not in fields:
            raise AttributeError(f"{name} has no field {field}")
        wanted = type(object.__getattribute__(self, field))
        if type(value) is not wanted and not (wanted is list and isinstance(value, (list, tuple))):
            raise TypeError(f"{name}.{field} must be {wanted.__name__}, not {type(value).__name__}")
        if wanted is list and any(isinstance(v, np.generic) for v in value[:5]):
            raise TypeError(f"{name}.{field} holds NumPy scalars; convert them to plain Python numbers")
        object.__setattr__(self, field, value)

    MESSAGES[name] = type(name, (), {"__init__": __init__, "__setattr__": __setattr__})


message("Time", sec=int, nanosec=int)
message("Header", stamp="Time", frame_id=str)
message("Point", x=float, y=float, z=float)
message("Vector3", x=float, y=float, z=float)
message("Quaternion", x=float, y=float, z=float, w=1.0)
message("Pose", position="Point", orientation="Quaternion")
message("PoseStamped", header="Header", pose="Pose")
message("PoseArray", header="Header", poses=list)
message("PoseWithCovariance", pose="Pose", covariance=list)
message("PoseWithCovarianceStamped", header="Header", pose="PoseWithCovariance")
message("Twist", linear="Vector3", angular="Vector3")
message("TwistWithCovariance", twist="Twist", covariance=list)
message("Transform", translation="Vector3", rotation="Quaternion")
message("TransformStamped", header="Header", child_frame_id=str, transform="Transform")
message("MapMetaData", map_load_time="Time", resolution=float, width=int, height=int, origin="Pose")
message("OccupancyGrid", header="Header", info="MapMetaData", data=list)
message("Odometry", header="Header", child_frame_id=str, pose="PoseWithCovariance", twist="TwistWithCovariance")
message("Path", header="Header", poses=list)
message("LaserScan", header="Header", angle_min=float, angle_max=float, angle_increment=float, time_increment=float, scan_time=float,
        range_min=float, range_max=float, ranges=list, intensities=list)


def install():
    """Put the fake modules where `import rclpy` and friends will find them, and start with an empty bus."""
    global BUS
    BUS = Bus()

    def module(name, **content):
        sys.modules[name] = types.ModuleType(name)
        for key, value in content.items():
            setattr(sys.modules[name], key, value)

    pick = lambda *names: {n: MESSAGES[n] for n in names}                             # noqa: E731
    module("rclpy", init=lambda: None, ok=lambda: True, spin=lambda node: None, try_shutdown=lambda: None)
    module("rclpy.node", Node=Node)
    module("rclpy.qos", QoSProfile=QoSProfile, qos_profile_sensor_data=QoSProfile(5),
           DurabilityPolicy=types.SimpleNamespace(TRANSIENT_LOCAL="transient_local"))
    module("geometry_msgs")
    module("geometry_msgs.msg", **pick("Pose", "PoseArray", "PoseStamped", "PoseWithCovarianceStamped", "TransformStamped", "Twist"))
    module("nav_msgs")
    module("nav_msgs.msg", **pick("OccupancyGrid", "Odometry", "Path"))
    module("sensor_msgs")
    module("sensor_msgs.msg", **pick("LaserScan"))
    module("tf2_ros", TransformBroadcaster=TransformBroadcaster)
    return BUS

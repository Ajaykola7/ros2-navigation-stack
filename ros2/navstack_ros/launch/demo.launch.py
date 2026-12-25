"""Simulator and navigator together. Send a goal from RViz ("2D Goal Pose") or with `ros2 topic pub`."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def number(name):
    return ParameterValue(LaunchConfiguration(name), value_type=int)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("seed", default_value="3", description="which random world to load"),
        DeclareLaunchArgument("people", default_value="5"),
        DeclareLaunchArgument("controller", default_value="mppi", description="mppi or pursuit"),
        Node(package="navstack_ros", executable="simulator", output="screen", parameters=[{"seed": number("seed"), "people": number("people")}]),
        Node(package="navstack_ros", executable="navigator", output="screen", parameters=[{"controller": LaunchConfiguration("controller")}]),
    ])

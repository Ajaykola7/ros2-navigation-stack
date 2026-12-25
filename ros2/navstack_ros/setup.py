from glob import glob

from setuptools import setup

setup(
    name="navstack_ros",
    version="0.1.0",
    packages=["navstack_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/navstack_ros"]),
        ("share/navstack_ros", ["package.xml"]),
        ("share/navstack_ros/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ajay Kola",
    maintainer_email="Ajaykola7@users.noreply.github.com",
    description="ROS 2 nodes for navcore",
    license="MIT",
    entry_points={"console_scripts": ["navigator = navstack_ros.navigator_node:main", "simulator = navstack_ros.simulator_node:main"]},
)

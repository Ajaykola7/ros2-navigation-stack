"""Watch one trip: the robot is put down somewhere, works out where it is, and drives to a goal among people.

    python3 demo.py                        writes out/trip.gif
    python3 demo.py --seed 7 --people 8 --controller pursuit
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from navcore.gridmap import office_map
from navcore.navigator import Navigator, NavigatorOptions
from navcore.scenarios import make_trip
from navcore.simulator import ROBOT_RADIUS, Person

INK, MUTED, BLUE, ORANGE, GREEN = "#1f2430", "#8a90a0", "#2f6fde", "#e07b2c", "#2a9d6f"


def record(trip, navigator, limit=90.0, every=3):
    """Drive the trip and keep what is needed to draw it."""
    sim, frames, trail = trip.simulator, [], []
    navigator.go_to(trip.goal)
    count = 0
    while sim.time < limit and not sim.collided:
        scan = sim.scan()
        command = navigator.step(sim.odometry, scan)
        trail.append(sim.pose[:2].copy())
        if count % every == 0 or navigator.status == "arrived":
            hit = scan.ranges < scan.max_range
            angle = sim.pose[2] + scan.angles[hit]
            frames.append({
                "time": sim.time, "pose": sim.pose.copy(), "status": navigator.status, "trail": np.array(trail),
                "people": np.array([p.position() for p in sim.people]).reshape(-1, 2),
                "particles": navigator.localizer.particles[::max(1, len(navigator.localizer.particles) // 600), :2].copy(),
                "path": None if navigator.path is None or navigator.status != "driving" else navigator.path.copy(),
                "laser": sim.pose[:2] + scan.ranges[hit, None] * np.column_stack([np.cos(angle), np.sin(angle)])})
        if navigator.status == "arrived":
            break
        sim.step(command)
        count += 1
    return frames


def draw(trip, frames, path, fps=10, width=8.0):
    world = trip.simulator.world
    h, w = world.shape[0] * world.resolution, world.shape[1] * world.resolution
    figure, axes = plt.subplots(figsize=(width, width * h / w + 0.35), dpi=80)
    figure.subplots_adjust(0.01, 0.01, 0.99, 0.93)
    axes.imshow(np.where(world.occupied, 0.25, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower", extent=(0, w, 0, h), interpolation="nearest")
    axes.set_axis_off()
    axes.plot(*trip.goal[:2], marker="*", ms=16, color=GREEN, zorder=5)
    cloud = axes.scatter([], [], s=3, color=BLUE, alpha=0.35, lw=0)
    laser = axes.scatter([], [], s=3, color=ORANGE, lw=0)
    route, = axes.plot([], [], color=GREEN, lw=1.5, ls="--")
    trail, = axes.plot([], [], color=BLUE, lw=2)
    robot = axes.add_patch(Circle((0, 0), ROBOT_RADIUS, color=BLUE, zorder=6))
    nose, = axes.plot([], [], color="white", lw=2, zorder=7)
    people = [axes.add_patch(Circle((0, 0), Person.RADIUS, color=ORANGE, zorder=4)) for _ in trip.simulator.people]
    title = axes.set_title("", loc="left", fontsize=11, color=INK)

    def show(i):
        f = frames[min(i, len(frames) - 1)]
        x, y, yaw = f["pose"]
        cloud.set_offsets(f["particles"])
        laser.set_offsets(f["laser"])
        route.set_data(*(f["path"].T if f["path"] is not None else ([], [])))
        trail.set_data(*f["trail"].T)
        robot.center = x, y
        nose.set_data([x, x + ROBOT_RADIUS * np.cos(yaw)], [y, y + ROBOT_RADIUS * np.sin(yaw)])
        for patch, where in zip(people, f["people"]):
            patch.center = where
        title.set_text(f"{f['time']:4.1f} s   {f['status']}")

    animation = FuncAnimation(figure, show, frames=len(frames) + fps)
    animation.save(path, writer=PillowWriter(fps=fps))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--people", type=int, default=5)
    parser.add_argument("--controller", choices=("mppi", "pursuit"), default="mppi")
    parser.add_argument("--known-start", action="store_true", help="tell the robot where it starts")
    parser.add_argument("--out", default="out/trip.gif")
    arguments = parser.parse_args()
    grid = office_map()
    trip = make_trip(grid, arguments.seed, people=arguments.people)
    navigator = Navigator(grid, trip.start if arguments.known_start else None, arguments.seed, NavigatorOptions(controller=arguments.controller))
    frames = record(trip, navigator)
    print(f"{frames[-1]['status']} after {frames[-1]['time']:.1f} s" + (", hit something" if trip.simulator.collided else ""))
    pathlib.Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    draw(trip, frames, arguments.out)
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()

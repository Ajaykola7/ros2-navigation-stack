# ros2-navigation-stack

A navigation stack for a mobile robot, written from scratch: it works out where it is on a map, plans a way to the goal, and drives there among people who walk around. The core is plain Python and NumPy that runs and tests without ROS. Two thin ROS 2 nodes connect it to a robot or to the included simulator.

![A robot finds out where it is and drives through an office with people](docs/trip.gif)

The robot (blue) starts without knowing where it is. Orange dots are what its laser sees, orange circles are people, and the dashed line is the current plan.

## Quick start

```bash
pip install -r requirements.txt
python3 demo.py                                 # one trip, written to out/trip.gif
python3 -m unittest discover -s tests -t .      # 53 tests
```

With ROS 2 (written for Jazzy):

```bash
colcon build --base-paths ros2
source install/setup.bash
export PYTHONPATH="$PWD:$PYTHONPATH"            # so the nodes find navcore
ros2 launch navstack_ros demo.launch.py people:=5
```

Then give it a goal with "2D Goal Pose" in RViz, or on the command line:

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped "{header: {frame_id: map}, pose: {position: {x: 5.3, y: 2.3}, orientation: {w: 1.0}}}"
```

In your own code, without ROS:

```python
from navcore.gridmap import GridMap
from navcore.navigator import Navigator

robot = Navigator(GridMap.load("office.yaml"))      # the same map files ROS uses; no start pose needed
robot.go_to((5.3, 2.3))
while robot.status != "arrived":
    speed, turn = robot.step(odometry, scan)        # 10 times a second
```

## Results

All numbers come from a simulated 20 x 14 m office with six rooms, sensor noise and wheel slip, on random trips that were not used while tuning.

### Getting to the goal

200 trips of 8 m or more, with 5 people walking around and 3 boxes that are not on the map:

| Controller | Arrived | 95% interval | Collisions | Ran out of time | Time per trip (median) | Closest to a person (median) |
|---|---|---|---|---|---|---|
| Bug2 (no map, no planning) | 5/200 | 1 to 6% | 4 | 191 | 69.1 s | 0.13 m |
| Planned path + pure pursuit | 180/200 | 85 to 93% | 17 | 3 | 23.5 s | 0.09 m |
| Predictive control, people seen as obstacles | 192/200 | 92 to 98% | 5 | 3 | 20.4 s | 0.15 m |
| **Predictive control, people's motion predicted** | **197/200** | **96 to 99%** | **2** | **1** | **22.4 s** | **0.17 m** |

People in the simulator stop rather than walk into the robot, but do not walk around it, so one who stops in a doorway has to be dealt with.

- **Predictive control is much safer** than following the planned path with an emergency stop: 2 collisions instead of 17, in about the same time. Comparing trip by trip, that is not chance (p = 0.0002 for arriving).
- **Predicting where people will walk may help a little more,** with 2 collisions instead of 5, but on 200 trips that could still be luck (p = 0.18). It is also more careful, and takes 3 s longer on average.
- **It keeps up easily.** The robot decides 10 times a second, and one step of the full system takes 4 ms (median) on an Apple M3 Pro, 99% of them under 26 ms.

Reproduce this with `python3 scripts/benchmark.py navigation --runs 200`, `timing`, and `localization --runs 50` for the table below.

### Knowing where it is

50 runs of 80 s per row, with 3 people around:

| Situation | Right in the end | Seconds until right for good: median | 9 of 10 runs | Error afterwards (median) |
|---|---|---|---|---|
| Known start, then driving | 50/50 | 0.0 s | 0.0 s | 1.6 cm |
| Unknown start, anywhere on the map | 50/50 | 0.0 s | 0.0 s | 1.6 cm |
| Unknown start, first guesses simply scattered | 50/50 | 1.3 s | 8.9 s | 1.5 cm |
| Picked up and moved after 20 s | 50/50 | 0.2 s | 0.4 s | 1.5 cm |
| Picked up and moved, recovery switched off | 0/50 | - | - | - |

## How it works

```
odometry + laser -> localization -> what is not on the map? -> still: obstacle layer -> distance to the goal from everywhere
                                                            -> moving: people tracker ->            |
                                                                                        predictive control -> speed, turn rate
```

| Module | What it does |
|---|---|
| `localization.py` | Monte Carlo localization: a set of pose guesses, weighted by how well each explains the scan. The number of guesses adapts. |
| `perception.py` | Adds and clears obstacles with every scan, and follows people with Kalman filters. |
| `planner.py` | One Dijkstra search from the goal gives the remaining distance from every cell, so replanning is cheap to query. |
| `control.py` | MPPI: simulates 700 variations of the plan for 2.8 s and averages them by cost. Pure pursuit for comparison. |
| `navigator.py` | Puts it together, with recovery when stuck and a look around when lost. |
| `simulator.py` | Robot, laser, wheel slip and people. |
| `ros2/navstack_ros` | The ROS 2 nodes, message conversion and launch file. |

### What went wrong on the way

- **Lookalike rooms.** Scattering 12,000 guesses over the building sounds like a lot, but few land within centimetres of the truth, so a similar room often won. In one trip the robot was sure it was 7 m from where it stood, for a minute. Now the first guesses are found coarse to fine: a blurred map first, then a sharper one. The second and third row of the table above show the difference.
- **Trusting predictions too much.** The first version expected people to keep walking, and drove at those who had stopped for it, sure they would be gone. It now plans for both: the person walks on, or stays.
- **Noticing it is lost.** The usual test, a drop in how well the scan fits, also fires in a crowd. The share of beams that the map can explain separates the two: at least 0.67 in 98% of crowded scans at the true pose, about 0.16 at a random wrong one.
- **Freezing.** Once somebody was closer than the safety margin, every option counted as a collision, so the robot stood still or left by the wrong side. The margin now shrinks to the current gap, and only getting closer counts.

## Limits

- **Simulation only.** It has not driven a real robot. The simulator is simple: flat floor, round people, and a laser without reflections.
- **How the ROS nodes are tested.** The unit tests run them against a small stand-in for ROS with strict message types. A second CI job builds the package in a ROS 2 Jazzy container, launches it and checks that the robot arrives.
- **One map.** All trips are in the same office. Other layouts load from standard ROS map files but have not been measured.
- **Not a replacement for Nav2,** which has far more features, recovery behaviours and real-world testing. This is small enough to read in an afternoon.
- **A laser sees legs, not bodies.** Real person detection is harder than finding round shapes.

## References

- Fox, "Adapting the Sample Size in Particle Filters Through KLD-Sampling", IJRR 2003.
- Thrun, Burgard and Fox, "Probabilistic Robotics", 2005: the likelihood-field sensor model and odometry model.
- Williams et al., "Information-Theoretic Model Predictive Control", T-RO 2018: MPPI.
- Lumelsky and Stepanov, "Path-Planning Strategies for a Point Mobile Automaton", 1987: Bug2.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).

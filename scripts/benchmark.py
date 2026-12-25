"""Score localization and navigation on many random trips.

    python3 scripts/benchmark.py localization --runs 50
    python3 scripts/benchmark.py navigation --runs 200
    python3 scripts/benchmark.py timing               how long one step takes; run nothing else meanwhile

The controllers were tuned on seeds below 100. These runs use other seeds.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import binomtest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from navcore.bug2 import Bug2  # noqa: E402
from navcore.control import Mppi  # noqa: E402
from navcore.gridmap import office_map  # noqa: E402
from navcore.localization import Localizer, LocalizerOptions  # noqa: E402
from navcore.navigator import Navigator, NavigatorOptions  # noqa: E402
from navcore.planner import GoalField  # noqa: E402
from navcore.scenarios import make_trip, run_trip  # noqa: E402

FIRST_SEED = 1000
GRID = office_map()
CONTROLLERS = {
    "Bug2 (no map, no planning)": None,
    "Planned path + pure pursuit": dict(controller="pursuit"),
    "Predictive control, people seen as obstacles": dict(predict_people=False),
    "Predictive control, people's motion predicted": dict(),
}
SITUATIONS = {
    "Known start, then driving": dict(known=True),
    "Unknown start, anywhere on the map": dict(known=False),
    "Unknown start, first guesses simply scattered": dict(known=False, coarse_to_fine=False),
    "Picked up and moved after 20 s": dict(known=True, moved=True),
    "Picked up and moved, recovery switched off": dict(known=True, moved=True, recovery=False),
}


def wilson(successes, n, z=1.96):
    """95 % interval for a success rate."""
    p = successes / n
    middle, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def drive_trip(job, took=None):
    """One trip. `took` collects the seconds each step of the navigator needs."""
    name, seed, people = job
    trip = make_trip(GRID, seed, people=people)
    if CONTROLLERS[name] is None:
        bug, localizer = Bug2(trip.start, trip.goal), Localizer(GRID, trip.start, seed=seed)

        def controller(sim, scan):
            return bug.command(localizer.update(sim.odometry, scan), scan)
    else:
        navigator = Navigator(GRID, trip.start, seed, NavigatorOptions(**CONTROLLERS[name]))
        navigator.go_to(trip.goal)

        def controller(sim, scan):
            start = time.perf_counter()
            command = navigator.step(sim.odometry, scan)
            if took is not None:
                took.append(time.perf_counter() - start)
            return command
    result = run_trip(trip, controller)
    result.update(controller=name, seed=seed, people=people, shortest=trip.shortest)
    return result


def localize(job):
    """Drive from one random goal to the next for 80 s and record the position error at every step.

    The driver is told the true pose, so that this measures localization and nothing else.
    """
    name, seed = job
    setup = SITUATIONS[name]
    sim, rng = make_trip(GRID, seed, people=3).simulator, np.random.default_rng(seed)
    localizer = Localizer(GRID, sim.pose if setup["known"] else None, seed=seed,
                          options=LocalizerOptions(recovery=setup.get("recovery", True), coarse_to_fine=setup.get("coarse_to_fine", True)))
    driver, field, error = Mppi(seed=seed), None, []
    for step in range(800):
        if field is None or np.linalg.norm(sim.pose[:2] - field.goal) < 0.4 or step % 200 == 0:
            field = GoalField(sim.world, sim.world.free_poses(1, rng, 0.4)[0])
        people = np.array([np.r_[p.position(), p.velocity] for p in sim.people])
        sim.step(driver.command(sim.pose, sim.speed, field, sim.world, people))
        if setup.get("moved") and step == 200:
            sim.teleport(sim.world.free_poses(1, rng, 0.5)[0])
        estimate = localizer.update(sim.odometry, sim.scan())
        error.append(float(np.hypot(*(estimate - sim.pose)[:2])))
    error = np.array(error[201:] if setup.get("moved") else error)
    wrong = np.flatnonzero(error > 0.3)
    return {"situation": name, "seed": seed, "found": bool(np.median(error[-100:]) < 0.3), "collided": sim.collided,
            "seconds": 0.1 * float(wrong[-1] + 1 if len(wrong) else 0), "median_error": float(np.median(error[-300:]))}


def compare(results):
    """The last controller against each of the others on the same trips, with an exact sign test on the trips that only one of them finished."""
    by = {name: {r["seed"]: r for r in results if r["controller"] == name} for name in CONTROLLERS}
    best = list(CONTROLLERS)[-1]
    for name in list(CONTROLLERS)[:-1]:
        pairs = [(by[best][seed], by[name][seed]) for seed in by[best]]
        arrived = [(a["result"] == "arrived", b["result"] == "arrived") for a, b in pairs]
        wins, losses = sum(a and not b for a, b in arrived), sum(b and not a for a, b in arrived)
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        extra = [a["time"] - b["time"] for (a, b), both in zip(pairs, arrived) if all(both)]
        print(f"against {name!r}: {wins} trips only the last one finished, {losses} only the other one, p = {p:.2g}; "
              f"where both arrived it took {np.mean(extra):+.1f} s on average")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("localization", "navigation", "timing"))
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--people", type=int, default=5)
    parser.add_argument("--workers", type=int, default=5)
    arguments = parser.parse_args()
    seeds = range(FIRST_SEED, FIRST_SEED + arguments.runs)
    if arguments.what == "timing":
        took = []
        for seed in seeds[:5]:
            drive_trip((list(CONTROLLERS)[-1], seed, arguments.people), took)
        took = 1000 * np.array(took)
        print(f"{len(took)} steps: median {np.median(took):.0f} ms, 99% within {np.quantile(took, 0.99):.0f} ms, longest {took.max():.0f} ms")
        return
    with Pool(arguments.workers) as pool:
        if arguments.what == "localization":
            results = pool.map(localize, [(n, s) for s in seeds for n in SITUATIONS], chunksize=1)
            print("| Situation | Right in the end | Seconds until right for good: median | 9 of 10 runs | Error afterwards (median) |\n|---|---|---|---|---|")
            for name in SITUATIONS:
                mine = [r for r in results if r["situation"] == name]
                good = [r for r in mine if r["found"]]
                times = " | ".join(f"{np.quantile([r['seconds'] for r in good], q):.1f} s" for q in (0.5, 0.9)) if good else "- | -"
                errors = f"{100 * np.median([r['median_error'] for r in good]):.1f} cm" if good else "-"
                print(f"| {name} | {len(good)}/{len(mine)} | {times} | {errors} |")
        else:
            results = pool.map(drive_trip, [(n, s, arguments.people) for s in seeds for n in CONTROLLERS], chunksize=1)
            print("| Controller | Arrived | 95% interval | Collisions | Ran out of time | Time per trip (median) | Closest to a person (median) |\n|" + "---|" * 7)
            for name in CONTROLLERS:
                mine = [r for r in results if r["controller"] == name]
                arrived = [r for r in mine if r["result"] == "arrived"]
                low, high = wilson(len(arrived), len(mine))
                print(f"| {name} | {len(arrived)}/{len(mine)} | {100 * low:.0f} to {100 * high:.0f}% | {sum(r['result'] == 'collision' for r in mine)} | "
                      f"{sum(r['result'] == 'timeout' for r in mine)} | {np.median([r['time'] for r in arrived]):.1f} s | "
                      f"{np.median([r['closest_person'] for r in mine]):.2f} m |" if arrived else f"| {name} | 0/{len(mine)} |")
            print()
            compare(results)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / f"results/{arguments.what}_{getattr(arguments, 'people')}.json" if arguments.what == "navigation" else ROOT / "results/localization.json").write_text(
        json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()

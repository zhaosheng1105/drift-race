"""Test smaller lead gaps and higher challenger approach speeds."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

if __package__:
    from .defense import load_track, run, start_state
    from .defense_replicate import NOMINAL
    from .engine import to_world
else:
    from defense import load_track, run, start_state
    from defense_replicate import NOMINAL
    from engine import to_world
from model import rectangle_margin, road_margin


def closing_cases():
    bend, track, refs = load_track()
    nominal = NOMINAL[0]
    ego = start_state(nominal.start, track, refs, speed_scale=nominal.ego_grid_scale,
                      offset=nominal.ego_offset)
    cases = []
    factors = product((.58, .73), (1.12, 1.22), (1, -1))
    for i, (gap, ratio, style) in enumerate(factors):
        start = nominal.start - gap
        unscaled = start_state(start, track, refs, offset=nominal.rival_offset)
        speed_scale = ratio * ego[3] / unscaled[3]
        rival = start_state(start, track, refs, speed_scale=speed_scale, offset=nominal.rival_offset)
        world = np.stack([to_world(bend, ego), to_world(bend, rival)])
        clearance = float(rectangle_margin(world[:1], world[1:])[0])
        if clearance <= 0. or min(road_margin(bend, world, 1.50)) <= 0.:
            raise ValueError(f"Invalid starting geometry at gap={gap} and speed ratio={ratio}")
        label = "outside" if style > 0 else "cutback"
        name = f"closing_{int(round(100*gap))}_{int(round(100*ratio))}_{label}"
        cases.append(replace(nominal, name=name, seed=6109 + 13*i, gap=gap, style=style,
                             rival_grid_scale=float(speed_scale)))
    return tuple(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output, closing_cases(), "closing_speed", defense_version=2)


if __name__ == "__main__":
    main()

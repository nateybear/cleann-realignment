import argparse

import pandas as pd
from pyprojroot.here import here

from .annealing import realign
from .distances import (
    DISTANCE_WEIGHTS,
    SCHOOL_COMPOSITE_WEIGHTS,
    DistanceData,
    distance_matrix,
)

TEAM_INFO_PATH = here("data.json")

parser = argparse.ArgumentParser(
    prog="cfb_realignment",
    description="Realign college football conferences by clustering teams on a "
    "weighted distance, then refining with simulated annealing.",
)

io = parser.add_argument_group("input/output")
io.add_argument(
    "--data",
    default=TEAM_INFO_PATH,
    help="team data: .json (name -> record) or .csv with a 'name' column "
    "(default: %(default)s)",
)
io.add_argument(
    "-o",
    "--output",
    default="-",
    help="where to write the realignment as JSON; '-' for stdout (default). "
    "Progress logging always goes to stderr.",
)

conf = parser.add_argument_group("conference constraints")
conf.add_argument("-k", "--num-conferences", type=int, default=13)
conf.add_argument("--min-size", type=int, default=9, help="min teams per conference")
conf.add_argument("--max-size", type=int, default=12, help="max teams per conference")

dist = parser.add_argument_group(
    "distance weights",
    "relative weight of each term in the combined distance; any non-negative "
    "numbers, normalized to sum to 1 (only the ratios matter)",
)
for _name, _cat in DISTANCE_WEIGHTS.items():
    dist.add_argument(
        f"--weight-{_name}",
        type=float,
        default=_cat.weight,
        metavar="W",
        help="(default: %(default)s)",
    )

school = parser.add_argument_group(
    "attribute weights",
    "relative weight of each school composite in the 'attributes' "
    "distance (normalized like the distance weights)",
)
for _name, _col in SCHOOL_COMPOSITE_WEIGHTS.items():
    school.add_argument(
        f"--school-weight-{_name}",
        type=float,
        default=_col.weight,
        metavar="W",
        help=f"composite of {', '.join(_col.names)} (default: %(default)s)",
    )

anneal = parser.add_argument_group("annealing")
anneal.add_argument("--rounds", type=int, default=100, help="annealing rounds")
anneal.add_argument(
    "--iterations", type=int, default=100_000, help="iterations per round"
)
anneal.add_argument(
    "--temperature", type=float, default=0.1, help="initial temperature"
)
anneal.add_argument(
    "--cooling", type=float, default=0.9995, help="per-iteration cooling factor"
)
anneal.add_argument(
    "--avg-stuck-rounds",
    type=int,
    default=5,
    help="mean rounds without improvement before a random restart",
)
anneal.add_argument("--seed", type=int, default=42, help="RNG seed")


def load_teams(path) -> pd.DataFrame:
    """Load team data, indexed by team name."""
    path = str(path)
    if path.endswith(".json"):
        return pd.read_json(path, orient="index")
    return pd.read_csv(path).set_index("name", drop=False)


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    """Scale non-negative weights so they sum to 1."""
    if any(w < 0 for w in weights.values()) or not any(weights.values()):
        raise ValueError(f"weights must be >= 0 with at least one > 0: {weights}")
    total = sum(weights.values())
    return {k: w / total for k, w in weights.items()}


def build_distance_matrix(args: argparse.Namespace | None = None, teams=None):
    """Combined, quantile-normalized distance matrix as a numpy array.

    Weights and data path come from the parsed `args` (defaults if None).
    """
    args = args or parser.parse_args([])
    if teams is None:
        teams = load_teams(args.data)
    data = DistanceData(
        teams,
        school_weights=_normalize(
            {k: getattr(args, f"school_weight_{k}") for k in SCHOOL_COMPOSITE_WEIGHTS}
        ),
    )
    weights = _normalize({k: getattr(args, f"weight_{k}") for k in DISTANCE_WEIGHTS})
    return distance_matrix(data, weights).to_numpy()


__all__ = ["build_distance_matrix", "load_teams", "parser", "realign"]

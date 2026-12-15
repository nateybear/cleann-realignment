import functools
from collections import namedtuple
from itertools import combinations
from typing import overload

import numpy as np
import pandas as pd
from haversine import haversine

Column = namedtuple("Column", ["names", "weight"])

SCHOOL_COMPOSITE_WEIGHTS = {
    "revenue": Column(["revenue"], 0.3),
    "success": Column(["winPct", "cfp", "natTitles"], 0.3),
    "talent": Column(["draftPicks", "blueChip"], 0.2),
    "brand": Column(["capacity", "dmaHouseholds"], 0.2),
}


class DistanceData:
    def __init__(
        self,
        df: pd.DataFrame,
        school_weights: dict[str, float] | None = None,
    ):
        self.df = df
        # per-composite weights for the "attributes" distance; defaults come
        # from SCHOOL_COMPOSITE_WEIGHTS
        self.school_weights = {
            key: (school_weights or {}).get(key, column.weight)
            for key, column in SCHOOL_COMPOSITE_WEIGHTS.items()
        }

    @functools.cached_property
    def score_matrix(self) -> pd.DataFrame:
        return score_matrix(self.df)

    @functools.cached_property
    def covariance_matrix(self) -> np.ndarray:
        return np.cov(self.score_matrix.T)

    @functools.cached_property
    def distance_matrix(self):
        teams = self.df.index
        out = pd.DataFrame(
            np.zeros((len(teams), len(teams))), index=teams, columns=teams
        )
        for team_a, team_b in combinations(teams, 2):
            point_a = self.df.loc[team_a, ["lat", "lng"]]
            point_b = self.df.loc[team_b, ["lat", "lng"]]
            out.loc[team_a, team_b] = out.loc[team_b, team_a] = haversine(
                point_a, point_b
            )
        return quantile_normalize(out)

    @functools.cached_property
    def rivalry_matrix(self) -> pd.DataFrame:
        out = pd.DataFrame(
            np.zeros((len(self.df), len(self.df)), dtype=bool),
            index=self.df.index,
            columns=self.df.index,
        )
        for team_a in self.df.index:
            rivals = [rival["team"] for rival in self.df.loc[team_a, "rivals"]]
            for team_b in rivals:
                out.loc[team_a, team_b] = True
        return out


def minmax_normalize[T: pd.Series | np.ndarray | pd.DataFrame](
    series: T,
) -> T:
    """
    Min-max normalize a column in a DataFrame.
    """
    min_val = series.min()
    max_val = series.max()
    return (series - min_val) / (max_val - min_val)


@overload
def quantile_normalize(x: pd.Series) -> pd.Series: ...


@overload
def quantile_normalize(x: pd.DataFrame) -> pd.DataFrame: ...


def quantile_normalize(
    x: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Quantile normalize a column in a DataFrame.
    """
    if isinstance(x, pd.Series):
        return x.rank(pct=True)

    df: pd.DataFrame = x
    rows, cols = np.triu_indices_from(df, k=1)
    unique_values = pd.DataFrame(
        {
            "team_a": df.index[r],
            "team_b": df.columns[c],
            "value": df.iloc[r, c],
        }
        for r, c in zip(rows, cols)
    )
    unique_values["value"] = unique_values["value"].rank(pct=True)

    out = pd.DataFrame(np.zeros(df.shape), index=df.index, columns=df.columns)
    for _, row in unique_values.iterrows():
        out.loc[row["team_a"], row["team_b"]] = row["value"]
        out.loc[row["team_b"], row["team_a"]] = row["value"]

    return out


def score_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score teams based on weighted columns.
    """
    return pd.DataFrame(
        {
            key: minmax_normalize(df[column.names]).mean(axis=1)
            for key, column in SCHOOL_COMPOSITE_WEIGHTS.items()
        },
        index=df.index,
    )


def distance_attributes(distance_data: DistanceData, team_a: str, team_b: str):
    S = distance_data.score_matrix
    V = distance_data.covariance_matrix
    W = np.diag([distance_data.school_weights[key] for key in SCHOOL_COMPOSITE_WEIGHTS])
    diff = S.loc[team_a] - S.loc[team_b]
    x = W @ diff
    return np.sqrt(x.T @ np.linalg.inv(V) @ x)


def distance_geographic(distance_data: DistanceData, team_a: str, team_b: str):
    """
    Calculate the geographic distance between two teams.
    """
    return distance_data.distance_matrix.loc[team_a, team_b]


def distance_rivalry(distance_data: DistanceData, team_a: str, team_b: str):
    return 1 - float(distance_data.rivalry_matrix.loc[team_a, team_b])


def distance_continuity(distance_data: DistanceData, team_a: str, team_b: str):
    """
    Calculate the continuity distance between two teams.
    """
    return float(
        distance_data.df.loc[team_a, "conf"] != distance_data.df.loc[team_b, "conf"]
    )


Category = namedtuple("Category", ["distance_function", "weight"])

DISTANCE_WEIGHTS = {
    "attributes": Category(distance_attributes, 0.25),
    "geographic": Category(distance_geographic, 0.4),
    "rivalry": Category(distance_rivalry, 0.25),
    "continuity": Category(distance_continuity, 0.1),
}


def distance_matrix(
    distance_data: DistanceData, weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """
    Calculate the distance matrix for all teams.

    `weights` overrides DISTANCE_WEIGHTS by category name.
    """
    weights = {
        key: (weights or {}).get(key, category.weight)
        for key, category in DISTANCE_WEIGHTS.items()
    }
    teams = distance_data.df.index
    out = pd.DataFrame(np.zeros((len(teams), len(teams))), index=teams, columns=teams)
    for team_a, team_b in combinations(teams, 2):
        dist = sum(
            category.distance_function(distance_data, team_a, team_b) * weights[key]
            for key, category in DISTANCE_WEIGHTS.items()
        )
        out.loc[team_a, team_b] = out.loc[team_b, team_a] = dist
    return quantile_normalize(out)

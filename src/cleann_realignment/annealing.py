import contextlib
import functools
import warnings
from collections import namedtuple

import jax
import numpy as np
from jax import numpy as jnp
from sklearn import cluster

from .distances import *

rng = np.random.default_rng(42)


@contextlib.contextmanager
def suppress_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@functools.partial(jax.jit, static_argnames=("n_labels", "max_size"))
def conference_objective(D, labels, n_labels, max_size):
    """Mean absolute pairwise distance within conferences."""
    total = 0.0

    for c in jnp.unique(labels, size=n_labels):
        idx = jnp.where(labels == c, size=max_size)[0]
        total += jnp.abs(D[jnp.ix_(idx, idx)]).mean()

    return total / n_labels


def anneal(
    D,
    labels,
    min_size,
    max_size,
    num_conferences,
    iterations=100000,
    temperature=0.1,
    cooling=0.99995,
    rng=rng,
):
    """Simulated annealing using inter-conference swaps."""

    labels = labels.copy()
    N = len(labels)

    current_score = conference_objective(
        D, labels, n_labels=num_conferences, max_size=max_size
    )

    best_labels = labels.copy()
    best_score = current_score

    T = temperature

    def next_legal_move():
        while True:
            if rng.random() < 0.35:  # 35% swap, 65% move
                # Swap two teams from different conferences
                a = rng.choice(N)
                # use inverse distance sample weights to favor swapping similar teams
                w = np.exp(-D[a] / D.max())
                w[a] = 0  # don't swap with self
                b = rng.choice(N, p=w / w.sum())
                if labels[a] != labels[b]:
                    return 2, a, b
            else:
                # Move a team from one conference to another, as long as it doesn't violate min_size
                # Choose a similar conference

                a = rng.choice(N)
                ca = labels[a]
                if np.sum(labels == ca) <= min_size:
                    continue
                candidates = np.unique(labels)
                sum_distances = np.apply_along_axis(
                    lambda c, a=a: (D[np.where(labels == c)[0], a] ** 2).mean(),
                    0,
                    candidates.reshape(1, -1),
                ).reshape(-1)
                probabilities = np.exp(-sum_distances / sum_distances.max())
                probabilities = np.where(candidates == ca, 0, probabilities)
                probabilities /= probabilities.sum()
                new_conference = rng.choice(candidates, p=probabilities)
                if np.sum(labels == new_conference) >= max_size:
                    continue
                return 1, a, new_conference

    def apply_move(move_type, a, b):
        if move_type == 2:
            labels[a], labels[b] = labels[b], labels[a]

            def revert():
                labels[a], labels[b] = labels[b], labels[a]

        else:
            ca = labels[a]
            labels[a] = b

            def revert():
                labels[a] = ca

        return revert

    for _ in range(iterations):
        move_type, a, b = next_legal_move()

        revert = apply_move(move_type, a, b)
        new_score = conference_objective(
            D, labels, n_labels=num_conferences, max_size=max_size
        )

        delta = new_score - current_score

        if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-12)):
            current_score += delta

            if current_score < best_score:
                best_score = current_score
                best_labels = labels.copy()
        else:
            revert()

        T *= cooling

    return best_labels, best_score


Clustering = namedtuple("Clustering", ["algorithm", "affinity_metric"])

default_clustering = lambda n: Clustering(
    algorithm=cluster.SpectralClustering(
        n_clusters=n, affinity="precomputed", assign_labels="cluster_qr"
    ),
    affinity_metric=True,
)


def realign(
    D,
    min_size,
    max_size,
    num_conferences,
    n_annealing_rounds=100,
    anneal_iterations=100_000,
    temperature=0.1,
    cooling=0.9995,
    clustering=None,
    avg_stuck_rounds=5,
    rng=rng,
):
    """
    KMeans initialization -> rebalancing -> simulated annealing.
    """

    if clustering is None:
        clustering = default_clustering(num_conferences)

    N = len(D)

    # Choose number of conferences
    min_k = int(np.ceil(N / max_size))
    max_k = N // min_size

    if min_k > max_k:
        raise ValueError("Infeasible conference sizes")

    best_labels = None
    best_score = np.inf

    with suppress_warnings():
        labels = clustering.algorithm.fit_predict(
            D.max() - D if clustering.affinity_metric else D
        )

    score = np.inf

    stuck_rounds = 0

    # model as negative binomial to smooth the geometric a bit
    r = 2
    p = min(0.95, r / avg_stuck_rounds)
    will_wait = r + rng.negative_binomial(r, p)
    print(f"Will restart after {will_wait} failed rounds")

    for restart in range(n_annealing_rounds):
        if stuck_rounds >= will_wait:
            print("Random restart")
            with suppress_warnings():
                labels = clustering.algorithm.fit_predict(
                    D.max() - D if clustering.affinity_metric else D
                )
            will_wait = r + rng.negative_binomial(r, p)
            print(f"Will restart after {will_wait} failed rounds")

        # Simulated annealing
        labels, new_score = anneal(
            D,
            labels,
            min_size,
            max_size,
            num_conferences,
            iterations=anneal_iterations,
            temperature=temperature,
            cooling=cooling,
            rng=rng,
        )

        if new_score == score:
            stuck_rounds += 1
        else:
            stuck_rounds = 0

        score = new_score

        if score < best_score:
            best_score = score
            best_labels = labels.copy()

        print(
            f"Annealing Round {restart + 1}/{n_annealing_rounds}: Objective = {score:.4f} (Best: {best_score:.4f})"
        )

    return best_labels, best_score

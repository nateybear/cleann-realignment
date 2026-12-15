import contextlib
import json
import sys

import numpy as np

from . import build_distance_matrix, load_teams, parser, realign


def main(argv=None):
    args = parser.parse_args(argv)

    teams = load_teams(args.data)
    D = build_distance_matrix(args, teams)

    # realign() prints progress; keep stdout clean for the JSON result
    with contextlib.redirect_stdout(sys.stderr):
        labels, score = realign(
            D,
            min_size=args.min_size,
            max_size=args.max_size,
            num_conferences=args.num_conferences,
            n_annealing_rounds=args.rounds,
            anneal_iterations=args.iterations,
            temperature=args.temperature,
            cooling=args.cooling,
            avg_stuck_rounds=args.avg_stuck_rounds,
            rng=np.random.default_rng(args.seed),
        )

    result = {
        "score": float(score),
        "conferences": {
            str(c): sorted(teams.index[labels == c])
            for c in sorted(np.unique(labels).tolist())
        },
    }
    out = json.dumps(result, indent=2)
    if args.output == "-":
        print(out)
    else:
        with open(args.output, "w") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()

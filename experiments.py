"""Run thesis experiments or summarize the paper designs as CSV."""

import argparse
import math
import csv
import random
import statistics
import sys
from collections import Counter
from itertools import groupby

import numpy as np

from design_matrix import DesignMatrix, design_dimensions
import search

RANK_CASES = ((4, 4, 5), (7, 2, 13), (7, 8, 8))


def compare(s, beta, m, trials, seed):
    """Compare pairs of greedy and randomly generated balanced designs."""
    random.seed(seed)
    np.random.seed(seed)
    outcomes = Counter()
    for _ in range(trials):
        greedy = DesignMatrix(s=s, beta=beta, m=m)
        baseline = DesignMatrix(s=s, beta=beta, m=m, random_init=True)
        outcomes[greedy.is_better(baseline)] += 1
    return outcomes


def _comparison_rows(args):
    for side in ("lower", "upper") if args.side == "both" else (args.side,):
        for s in args.levels:
            for beta in args.indices:
                lower, upper = design_dimensions(s, beta)
                m = lower if side == "lower" else upper
                outcomes = compare(s, beta, m, args.trials, args.seed)
                yield {
                    "side": side,
                    "s": s,
                    "beta": beta,
                    "m": m,
                    "trials": args.trials,
                    "seed": args.seed,
                    "greedy_wins": outcomes["win"],
                    "ties": outcomes["tie"],
                    "random_wins": outcomes["loss"],
                    "random_win_percent": 100 * outcomes["loss"] / args.trials,
                }


def _average_ranks(values):
    ranks = [0.0] * len(values)
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    start = 1
    for _, group in groupby(ordered, key=lambda item: item[1]):
        tied = list(group)
        rank = start + (len(tied) - 1) / 2
        for index, _ in tied:
            ranks[index] = rank
        start += len(tied)
    return ranks


def _rank_rows(args):
    np.random.seed(args.seed)
    for s, beta, m in args.case or RANK_CASES:
        if s * beta > s ** m and not args.include_duplicates:
            raise ValueError("Distinct rows are impossible for this design size.")

        sample = []
        for _ in range(args.samples * 100):
            design = DesignMatrix(s=s, beta=beta, m=m, random_init=True)
            if args.include_duplicates or not design.distance[0]:
                sample.append(design)
                if len(sample) == args.samples:
                    break
        else:
            raise ValueError("Too few distinct-row designs were sampled.")

        exact_ranks = _average_ranks([design.distance_counts() for design in sample])
        for q in range(1, args.q_max + 1):
            if args.include_duplicates:
                scores = [design.log_mm_cost(q=q, epsilon=args.epsilon) for design in sample]
            else:
                # Multiply the inverse-power sum by L**q to preserve exact ties.
                # The positive qth root does not change the ordering.
                L = math.lcm(*range(1, m + 1))
                weights = [0] + [(L // k)**q for k in range(1, m + 1)]
                scores = [sum(weights[k] * int(n) for k, n in d.distance.items())
                          for d in sample]
            try:
                correlation = statistics.correlation(exact_ranks, _average_ranks(scores))
            except statistics.StatisticsError:
                correlation = None
            yield {
                "s": s,
                "beta": beta,
                "m": m,
                "q": q,
                "samples": args.samples,
                "seed": args.seed,
                "include_duplicates": args.include_duplicates,
                "epsilon": args.epsilon,
                "spearman": correlation,
            }


def _write_csv(rows):
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Use a positive integer.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    comparison = commands.add_parser("compare", help="Run the greedy-versus-random grid.")
    comparison.add_argument("--levels", type=_positive_int, nargs="+", default=range(2, 8))
    comparison.add_argument("--indices", type=_positive_int, nargs="+", default=range(2, 9))
    comparison.add_argument("--side", choices=("lower", "upper", "both"), default="both")
    comparison.add_argument("--trials", type=_positive_int, default=5000)
    comparison.add_argument("--seed", type=int, default=123)

    ranking = commands.add_parser("rank", help="Compare modified MM and exact Hamming ranks.")
    ranking.add_argument("--case", nargs=3, type=_positive_int, action="append", metavar=("S", "BETA", "M"))
    ranking.add_argument("--samples", type=_positive_int, default=1000)
    ranking.add_argument("--q-max", type=_positive_int, default=20)
    ranking.add_argument("--seed", type=int, default=123)
    ranking.add_argument("--epsilon", type=float, default=0.1)
    ranking.add_argument("--include-duplicates", action="store_true")

    commands.add_parser("run", help="Rebuild all 70 connected searches from seed 1.")
    commands.add_parser("verify", help="Validate the paper dataset and handoffs.")
    commands.add_parser("summarize", help="Print the paper stage results as CSV.")
    args = parser.parse_args()
    try:
        if args.command == "compare":
            _write_csv(_comparison_rows(args))
        elif args.command == "rank":
            _write_csv(_rank_rows(args))
        elif args.command == "run":
            search.run()
        elif args.command == "verify":
            search.load()
            print("Verified 70 connected records.")
        else:
            _write_csv(search.summary())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())

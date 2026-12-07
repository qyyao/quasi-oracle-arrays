"""Balanced designs and their Hamming-distance criteria."""

import math
import random
from collections import Counter
from itertools import combinations

import numpy as np


from functools import lru_cache


@lru_cache(64)
def _pairs(n):
    return np.triu_indices(n, 1)


def design_dimensions(s, beta):
    """Return the floor and ceiling of the oracle-array dimension."""
    if s < 2 or beta < 2:
        raise ValueError("s and beta must be at least 2.")
    quotient, remainder = divmod(s * beta - 1, beta - 1)
    return quotient, quotient + bool(remainder)


class DesignMatrix:
    """A design with n = s * beta runs, m factors and s levels."""

    def __init__(self, matrix=None, s=None, beta=None, m=None, random_init=False):
        self.s = s
        self.beta = beta
        self.m = m
        self.n = s * beta if s is not None and beta is not None else None

        if matrix is None:
            if None in (s, beta, m) or min(s, beta, m) < 1:
                raise ValueError("Supply positive s, beta and m to construct a design.")
            constructor = (
                self._random_matrix_constructor
                if random_init
                else self._matrix_constructor
            )
            matrix = constructor(m, s, beta)
        self.matrix = matrix

    @property
    def matrix(self):
        return self._matrix

    @matrix.setter
    def matrix(self, value):
        if value is None:
            self._matrix = None
            self.distance = None
            return

        matrix = np.asarray(value)
        if matrix.ndim != 2:
            raise ValueError("A design matrix must be two-dimensional.")
        n, m = matrix.shape
        if self.s is not None and self.beta is not None and n != self.s * self.beta:
            raise ValueError("The number of rows must equal s * beta.")
        if self.m is not None and m != self.m:
            raise ValueError("The number of columns must equal m.")

        self._matrix = matrix
        self.n, self.m = n, m
        i, j = _pairs(n)
        self.distance = Counter(np.count_nonzero(matrix[i] != matrix[j], axis=1).tolist())

    def _random_matrix_constructor(self, m, s, beta):
        matrix = np.empty((s * beta, m), dtype=int)
        levels = np.tile(np.arange(s), beta)
        for column in range(m):
            np.random.shuffle(levels)
            matrix[:, column] = levels
        return matrix

    def _matrix_constructor(self, m, s, beta):
        n = s * beta
        matrix = np.empty((n, m), dtype=int)
        coincidences = np.zeros((n, n), dtype=int)

        # Random first-column assignments preserve the research code's RNG sequence.
        for column in range(m):
            available = list(range(n))
            for level in range(s):
                group = [random.choice(available)]
                available.remove(group[0])

                while len(group) < beta:
                    scores = coincidences[np.ix_(available, group)].sum(axis=1)
                    minimum = scores.min()
                    candidates = [
                        row for row, score in zip(available, scores)
                        if score == minimum
                    ]
                    chosen = random.choice(candidates)
                    group.append(chosen)
                    available.remove(chosen)

                matrix[group, column] = level
                for first, second in combinations(group, 2):
                    coincidences[first, second] += 1
                    coincidences[second, first] += 1

        return matrix

    def generate_neighbour(self, column, first, second):
        matrix = self.matrix.copy()
        matrix[[first, second], column] = matrix[[second, first], column]
        return type(self)(matrix=matrix, s=self.s, beta=self.beta, m=self.m)

    def generate_random_neighbour(self, distance=1):
        """Sample distinct within-column swaps of unequal levels."""
        if distance < 0:
            raise ValueError("The number of swaps must be nonnegative.")

        matrix = self.matrix.copy()
        used = set()
        for _ in range(distance):
            swap = self._sample_swap(matrix, used)
            column, first, second = swap
            matrix[[first, second], column] = matrix[[second, first], column]
            used.add(swap)

        return type(self)(matrix=matrix, s=self.s, beta=self.beta, m=self.m)

    @staticmethod
    def _sample_swap(matrix, used):
        n, m = matrix.shape
        if n < 2 or m < 1:
            raise ValueError("No within-column swaps are available.")

        # Use the original rejection sampling, with a bounded fallback for
        # designs where every feasible swap has already been used.
        for _ in range(100):
            column = random.randrange(m)
            first, second = sorted(random.sample(range(n), 2))
            swap = (column, first, second)
            if swap not in used and matrix[first, column] != matrix[second, column]:
                return swap

        remaining = [
            (column, first, second)
            for column in range(m)
            for first, second in combinations(range(n), 2)
            if (column, first, second) not in used
            and matrix[first, column] != matrix[second, column]
        ]
        if not remaining:
            raise ValueError("No unused within-column swaps are available.")
        return random.choice(remaining)

    def distance_counts(self):
        """Return counts ordered from distance zero through m."""
        return tuple(self.distance[k] for k in range(self.m + 1))

    def print_distance(self):
        if not self.distance:
            print("Distance: Not calculated")
            return

        distances = " ".join(f"{k:>5}" for k in range(self.m + 1))
        counts = " ".join(f"{count:>5}" for count in self.distance_counts())
        print(f"Distance: {distances}\nCount:    {counts}")

    def is_better(self, other_dm):
        if (self.s, self.beta, self.m) != (other_dm.s, other_dm.beta, other_dm.m):
            raise ValueError("Cannot compare designs with different s, beta, or m.")

        own, other = self.distance_counts(), other_dm.distance_counts()
        if own < other:
            return "win"
        if own > other:
            return "loss"
        return "tie"

    def distance_rating(self):
        """Encode the lexicographic distance counts as an exact integer cost."""
        base = math.comb(self.n, 2) + 1
        cost = 0
        for count in self.distance_counts():
            cost = cost * base + count
        return cost

    def log_mm_cost(self, q=50, epsilon=0.1):
        """Return the log of the modified Morris–Mitchell sum before its root."""
        if q <= 0 or not 0 < epsilon < 1:
            raise ValueError("Use q > 0 and 0 < epsilon < 1.")

        terms = [
            math.log(count) - q * math.log(distance or epsilon)
            for distance, count in self.distance.items()
            if count
        ]
        if not terms:
            return -math.inf

        largest = max(terms)
        return largest + math.log(math.fsum(math.exp(term - largest) for term in terms))

    def MM_criteria_new(self, q=50, k=0.1):
        """Return the modified Morris–Mitchell criterion. k denotes epsilon."""
        return math.exp(self.log_mm_cost(q=q, epsilon=k) / q)

    def is_ideal(self):
        """Check whether every distance is at the floor or ceiling of the mean."""
        if not self.distance or self.s is None or self.n < 2:
            return False

        denominator = (self.n - 1) * self.s
        lower, remainder = divmod(self.n * (self.s - 1) * self.m, denominator)
        return all(k in (lower, lower + bool(remainder)) for k in self.distance)

    def min_hamming_distance(self):
        return min(self.distance, default=None) if self.distance else None

    def min_hamming_frequency(self):
        minimum = self.min_hamming_distance()
        return None if minimum is None else self.distance[minimum]

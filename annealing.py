"""Pure-Python simulated annealing and optimality checks for quasi-oracle arrays."""
from collections import Counter
from itertools import combinations
import math
import random


def hamming_counts(matrix, m):
    """Return exact unordered-pair Hamming distance counts f_0, ..., f_m."""
    observed = Counter(
        sum(a != b for a, b in zip(u, v))
        for u, v in combinations(matrix, 2)
    )
    return [observed[k] for k in range(m + 1)]


def min_distance_pair(counts):
    """Return (minimum_distance, frequency) for a distance frequency vector."""
    return next((k, v) for k, v in enumerate(counts) if v)


def is_ideal(counts):
    """True if all pairwise distances are equal or take two consecutive values."""
    nonzero = [k for k, v in enumerate(counts) if v]
    return bool(nonzero) and nonzero[-1] - nonzero[0] <= 1


def is_prop4_optimal(s, beta, m, counts):
    """True if the design satisfies Proposition 4 (s < beta <= 2s)."""
    if not (s < beta <= 2 * s and m >= 2):
        return False
    return min_distance_pair(counts) == (m - 2, s * (beta - s) * math.comb(m, 2))


def certificate(s, beta, m, counts):
    """Return 'I' (Lemma 1 / oracle array), 'P' (Proposition 4), or ''."""
    if is_ideal(counts):
        return "I"
    if is_prop4_optimal(s, beta, m, counts):
        return "P"
    return ""


def verify_matrix(matrix, s, beta, m, counts=None):
    """Validate matrix shape, level range, column balance, and distance counts."""
    n = s * beta
    if len(matrix) != n or any(len(row) != m for row in matrix):
        raise ValueError(f"Invalid shape for U({n}, {s}^{m})")
    if any(not (0 <= v < s) for row in matrix for v in row):
        raise ValueError(f"Level out of range for U({n}, {s}^{m})")
    expected_col = [beta] * s
    if any(sorted(Counter(col).values()) != expected_col for col in zip(*matrix)):
        raise ValueError(f"Column imbalance for U({n}, {s}^{m})")
    observed = hamming_counts(matrix, m)
    if counts is not None and observed != list(counts):
        raise ValueError(f"Distance counts mismatch for U({n}, {s}^{m})")
    return observed


def random_distinct_design(s, beta, m, seed):
    """Generate a deterministic balanced U(beta*s, s^m) design with distinct rows."""
    n = s * beta
    if n > s ** m:
        raise ValueError(f"Distinct rows are impossible for U({n}, {s}^{m})")
    rng = random.Random(f"random-start:{s}:{beta}:{m}:{seed}")
    base_col = [level for level in range(s) for _ in range(beta)]
    while True:
        cols = []
        for _ in range(m):
            col = base_col[:]
            rng.shuffle(col)
            cols.append(col)
        rows = [list(row) for row in zip(*cols)]
        if len({tuple(row) for row in rows}) == n:
            return rows


def simulated_annealing(
    matrix,
    s,
    beta,
    m,
    *,
    initial_temp=0.5,
    cooling=0.993,
    proposals_per_col=1000,
    levels=600,
    q=20,
    scale=10.0,
    seed=1,
):
    """Run pure-Python simulated annealing with incremental Hamming updates.

    Uses step-1 within-column swaps of unequal levels (preserving balance) and
    Metropolis acceptance on C(D) = scale * ln(sum_{k=1}^m f_k / k^q) with
    C(D) = +inf when f_0 > 0. Tracks the exact sequentially maximin incumbent
    visited during the trajectory and terminates immediately if a design proven
    sequentially maximin by Lemma 1 (ideal / oracle array) or Proposition 4 is
    reached.
    """
    n = s * beta
    cols = [[matrix[i][c] for i in range(n)] for c in range(m)]
    groups = [[[] for _ in range(s)] for _ in range(m)]
    for c in range(m):
        for i in range(n):
            groups[c][cols[c][i]].append(i)

    dist = [[0] * n for _ in range(n)]
    f = [0] * (m + 1)
    for i in range(n):
        ri = matrix[i]
        di_row = dist[i]
        for j in range(i + 1, n):
            rj = matrix[j]
            d = sum(1 for c in range(m) if ri[c] != rj[c])
            di_row[j] = dist[j][i] = d
            f[d] += 1

    if f[0]:
        raise ValueError("Simulated annealing requires a distinct-row starting design.")

    if certificate(s, beta, m, f):
        return [list(row) for row in matrix], f, True

    inv_pow = [0.0] + [k ** (-q) for k in range(1, m + 1)]
    d_up = [0.0] * (m + 1)
    d_dn = [0.0] * (m + 1)
    for d in range(1, m):
        d_up[d] = inv_pow[d + 1] - inv_pow[d]
    for d in range(2, m + 1):
        d_dn[d] = inv_pow[d - 1] - inv_pow[d]
    rev_m = tuple(range(m, 0, -1))

    cur_tot = 0.0
    for k in rev_m:
        ck = f[k]
        if ck:
            cur_tot += ck * inv_pow[k]
    best_f = f[:]
    best_cols = [col[:] for col in cols]

    # Precompute Proposition 4 target when applicable for O(1) optimality check.
    prop4_target = (
        s * (beta - s) * math.comb(m, 2)
        if (s < beta <= 2 * s and m >= 2)
        else -1
    )
    # Precompute ideal floor distance for O(1) Lemma 1 / oracle optimality check.
    total_pairs = n * (n - 1) // 2
    total_dist = m * n * (n - beta) // 2
    ideal_k, ideal_rem = divmod(total_dist, total_pairs)
    ideal_f_k = total_pairs - ideal_rem

    rng = random.Random(seed)
    rand_u = rng.random
    s_m1 = s - 1
    proposals = proposals_per_col * m
    temp = float(initial_temp)
    early_stop = False

    for _ in range(levels):
        neg_beta = scale / temp
        for _ in range(proposals):
            c = int(rand_u() * m)
            a = int(rand_u() * s)
            b = int(rand_u() * s_m1)
            if b >= a:
                b += 1
            ga = groups[c][a]
            gb = groups[c][b]
            pi = int(rand_u() * beta)
            pj = int(rand_u() * beta)
            i = ga[pi]
            j = gb[pj]
            di_row = dist[i]
            dj_row = dist[j]

            dsum = 0.0
            dup = False
            for k in ga:
                if k == i:
                    continue
                dk_j = dj_row[k]
                if dk_j == 1:
                    dup = True
                    break
                dsum += d_up[di_row[k]] + d_dn[dk_j]
            if dup:
                continue
            for k in gb:
                if k == j:
                    continue
                dk_i = di_row[k]
                if dk_i == 1:
                    dup = True
                    break
                dsum += d_dn[dk_i] + d_up[dj_row[k]]
            if dup:
                continue

            if dsum > 0.0:
                if rand_u() >= (cur_tot / (cur_tot + dsum)) ** neg_beta:
                    continue

            for k in ga:
                if k == i:
                    continue
                dk_i = di_row[k]
                f[dk_i] -= 1
                dk_i += 1
                f[dk_i] += 1
                di_row[k] = dist[k][i] = dk_i

                dk_j = dj_row[k]
                f[dk_j] -= 1
                dk_j -= 1
                f[dk_j] += 1
                dj_row[k] = dist[k][j] = dk_j

            for k in gb:
                if k == j:
                    continue
                dk_i = di_row[k]
                f[dk_i] -= 1
                dk_i -= 1
                f[dk_i] += 1
                di_row[k] = dist[k][i] = dk_i

                dk_j = dj_row[k]
                f[dk_j] -= 1
                dk_j += 1
                f[dk_j] += 1
                dj_row[k] = dist[k][j] = dk_j

            ga[pi] = j
            gb[pj] = i
            cols[c][i] = b
            cols[c][j] = a

            tot = 0.0
            for k in rev_m:
                ck = f[k]
                if ck:
                    tot += ck * inv_pow[k]
            cur_tot = tot

            if f < best_f:
                best_f = f[:]
                best_cols = [cl[:] for cl in cols]
                # Check proven optimality (Lemma 1 / oracle array or Proposition 4)
                if (
                    (best_f[ideal_k] == ideal_f_k and (ideal_rem == 0 or best_f[ideal_k + 1] == ideal_rem))
                    or (prop4_target > 0 and best_f[m - 2] == prop4_target and all(best_f[d] == 0 for d in range(m - 2)))
                ):
                    early_stop = True
                    break
        if early_stop:
            break
        temp *= cooling

    best_matrix = [[best_cols[c][r] for c in range(m)] for r in range(n)]
    verify_matrix(best_matrix, s, beta, m, best_f)
    return best_matrix, best_f, early_stop

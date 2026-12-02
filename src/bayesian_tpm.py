import numpy as np
from scipy.linalg import expm, logm
from scipy.special import gammaln


def marginal_log_likelihood(
    m_value: float,
    n_i: np.ndarray,
    alpha_i: np.ndarray
) -> float:

    """
    Compute the log marginal likelihood of the prior weight M for one rating row.

    Description:
        Implements equation (6.2) of the paper with beta set equal to alpha, i.e. the
        Dirichlet-multinomial marginal likelihood of the observed counts n_i given the
        prior probabilities alpha_i and the prior weight M. The term log(N! / prod(n!))
        does not depend on M and is dropped, because only the location of the maximum
        over M matters.

    Args:
        m_value (float)      : Candidate prior weight M (greater than or equal to 0).
        n_i (np.ndarray)     : Observed transition counts from rating i, shape (8,).
        alpha_i (np.ndarray) : Prior probabilities of row i from the S&P TPM, shape (8,).

    Returns:
        float: Log marginal likelihood up to an additive constant. Higher is better.
    """

    # Guard against log of zero at the lower bound of M
    m_eff = max(float(m_value), 1e-9)
    a_ij = np.maximum(alpha_i * m_eff, 1e-12)
    log_l = np.sum(gammaln(n_i + a_ij) - gammaln(a_ij))
    log_l += gammaln(m_eff) - gammaln(n_i.sum() + m_eff)
    return float(log_l)


def find_optimal_m(
    n_i: np.ndarray,
    alpha_i: np.ndarray,
    prev_default_prob: float = None,
    m_max: int = 1_000_000_000
) -> int:

    """
    Find the integer M* that maximises the marginal likelihood for one rating row.

    Description:
        Searches an integer grid (dense up to 500, log-spaced above) for the M that
        maximises equation (6.2). When prev_default_prob is given, candidates whose
        posterior P(Default) does not exceed that of the better rating are excluded,
        which enforces the strict ordering constraint of the paper. When the data agree
        with the prior, the likelihood keeps rising towards M = infinity, so a very large
        M* only means that the prior is fully trusted and its exact value is not identified.

    Args:
        n_i (np.ndarray)          : Observed transition counts from rating i, shape (8,).
        alpha_i (np.ndarray)      : Prior probabilities of row i, shape (8,).
        prev_default_prob (float) : Posterior P(Default) of the next better rating (Default: None).
        m_max (int)               : Upper bound of the search grid (Default: 1,000,000,000).

    Returns:
        int: Optimal prior weight M* for the row.
    """

    # Integer grid covering small and very large prior weights
    log_grid = np.floor(10 ** np.arange(2, np.log10(m_max + 1), 0.05)).astype(np.int64)
    grid = np.unique(np.concatenate([np.arange(0, 501), log_grid]))

    # Vectorised marginal likelihood over the whole grid
    total = n_i.sum()
    m_eff = np.maximum(grid.astype(float), 1e-9)
    a_ij = np.maximum(alpha_i[None, :] * m_eff[:, None], 1e-12)
    log_l = (gammaln(n_i[None, :] + a_ij) - gammaln(a_ij)).sum(axis=1)
    log_l = log_l + gammaln(m_eff) - gammaln(total + m_eff)

    # Strict ordering constraint on the posterior default probability
    if prev_default_prob is not None:
        post_default = (alpha_i[-1] * grid + n_i[-1]) / (grid + total)
        log_l = np.where(post_default > prev_default_prob, log_l, -np.inf)

    return int(grid[np.argmax(log_l)])


def find_all_optimal_m(
    sample_counts: np.ndarray,
    prior_tpm: np.ndarray,
    m_max: int = 1_000_000_000
) -> np.ndarray:

    """
    Find M* for every rating row by sequential constrained optimisation.

    Description:
        Solves rows from AAA down to CCC/C. The posterior P(Default) of each solved row is
        passed to the next row as a lower bound, so the default probabilities strictly
        increase as the rating worsens. The Default row is absorbing and receives M = 0.

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM such as S&P Global in decimals, shape (8, 8).
        m_max (int)                : Upper bound of the search grid (Default: 1,000,000,000).

    Returns:
        np.ndarray: Optimal prior weights M*, shape (8,). The last element is 0.
    """

    n_ratings = sample_counts.shape[0]
    optimal_m = np.zeros(n_ratings)
    prev_default_prob = None

    # Rows are solved one by one because each depends on the previous row
    for i in range(n_ratings - 1):
        n_i = sample_counts[i]
        alpha_i = prior_tpm[i]
        optimal_m[i] = find_optimal_m(n_i, alpha_i, prev_default_prob, m_max)
        prev_default_prob = (alpha_i[-1] * optimal_m[i] + n_i[-1]) / (optimal_m[i] + n_i.sum())

    return optimal_m


def compute_posterior_tpm(
    sample_counts: np.ndarray,
    prior_tpm: np.ndarray,
    optimal_m: np.ndarray
) -> np.ndarray:

    """
    Compute the posterior TPM as the expected value of the Dirichlet posterior.

    Description:
        Applies equation (5) of the paper row by row:
        pi(i, j) = (alpha(i, j) * M_i + n(i, j)) / (M_i + N_i).
        M_i controls the weight of the prior against the sample. The Default row is set
        to the absorbing state.

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM in decimals, shape (8, 8).
        optimal_m (np.ndarray)     : Prior weights M* per row, shape (8,).

    Returns:
        np.ndarray: Posterior TPM, shape (8, 8).
    """

    posterior = np.zeros_like(prior_tpm, dtype=float)
    m_live = optimal_m[:-1, None]
    n_live = sample_counts[:-1]
    totals = n_live.sum(axis=1, keepdims=True)
    posterior[:-1] = (prior_tpm[:-1] * m_live + n_live) / (m_live + totals)

    # Default is an absorbing state
    posterior[-1, -1] = 1.0
    return posterior


def tpm_to_generator(
    tpm: np.ndarray,
    h: float = 1.0
) -> np.ndarray:

    """
    Convert a TPM into its generator matrix.

    Description:
        Implements equation (7.2) of the paper, Q(h) = ln(P(h)) / h, using the matrix
        logarithm. The result is an exact generator only if all off-diagonal entries are
        non-negative, which fails whenever the TPM contains zero probabilities.

    Args:
        tpm (np.ndarray) : Transition probability matrix over horizon h, shape (8, 8).
        h (float)        : Horizon of the TPM in years (Default: 1.0).

    Returns:
        np.ndarray: Generator matrix Q, shape (8, 8).
    """

    return np.real(logm(tpm)) / h


def generator_to_tpm(
    generator: np.ndarray,
    h: float = 1.0
) -> np.ndarray:

    """
    Convert a generator matrix into a TPM over horizon h.

    Description:
        Implements equation (7.1) of the paper, P(h) = exp(h * Q), using the matrix
        exponential. An exact generator guarantees a proper Markov transition matrix.

    Args:
        generator (np.ndarray) : Generator matrix Q, shape (8, 8).
        h (float)              : Horizon in years (Default: 1.0).

    Returns:
        np.ndarray: Transition probability matrix over horizon h, shape (8, 8).
    """

    return np.real(expm(h * generator))


def is_exact_generator(
    generator: np.ndarray,
    tol: float = 1e-10
) -> bool:

    """
    Check whether a matrix is an exact generator.

    Description:
        An exact generator has non-negative off-diagonal entries and rows that sum to
        zero. A TPM is a proper Markov transition matrix only if its generator is exact.

    Args:
        generator (np.ndarray) : Candidate generator matrix, shape (8, 8).
        tol (float)            : Numerical tolerance (Default: 1e-10).

    Returns:
        bool: True when the matrix satisfies both conditions.
    """

    off_diagonal = generator[~np.eye(generator.shape[0], dtype=bool)]
    return bool(np.all(off_diagonal >= -tol) and np.all(np.abs(generator.sum(axis=1)) <= tol))


def diagonal_adjustment(
    generator: np.ndarray
) -> np.ndarray:

    """
    Adjust a generator with equations (8.1) and (8.2) of the paper.

    Description:
        Negative off-diagonal entries are set to zero, other off-diagonal entries are
        kept, and each diagonal entry is set to the negative sum of its off-diagonal
        entries so that every row sums to zero. The paper labels these formulas Diagonal
        Adjustment, but the numbers printed in Tables 9 and 10 are the output of this
        function.

    Args:
        generator (np.ndarray) : Raw generator matrix, shape (8, 8).

    Returns:
        np.ndarray: Exact generator matrix, shape (8, 8).
    """

    adjusted = np.maximum(generator, 0.0)
    np.fill_diagonal(adjusted, 0.0)
    np.fill_diagonal(adjusted, -adjusted.sum(axis=1))
    return adjusted


def weighted_adjustment(
    generator: np.ndarray
) -> np.ndarray:

    """
    Adjust a generator with equations (9.1) and (9.2) of the paper.

    Description:
        Negative off-diagonal entries are set to zero giving q*, then every entry is
        reduced by |q*(i, j)| * sum_s q*(i, s) / sum_s |q*(i, s)|. The correction is shared
        by the diagonal and the positive off-diagonal entries in proportion to their size.
        Rows with no mass (Default) are left unchanged. The numbers printed in Tables 7
        and 8 are the output of this function, which is the headline result of the paper.

    Args:
        generator (np.ndarray) : Raw generator matrix, shape (8, 8).

    Returns:
        np.ndarray: Exact generator matrix, shape (8, 8).
    """

    q_star = generator.copy()
    off_diagonal = ~np.eye(generator.shape[0], dtype=bool)
    q_star[off_diagonal & (q_star < 0)] = 0.0

    numerator = q_star.sum(axis=1, keepdims=True)
    denominator = np.abs(q_star).sum(axis=1, keepdims=True)
    denominator[denominator == 0] = 1.0
    return q_star - np.abs(q_star) * numerator / denominator


def check_tpm_properties(
    tpm: np.ndarray
) -> dict:

    """
    Check the theoretical properties required of a credit-rating TPM.

    Description:
        Uses the criteria of the paper on rows AAA to CCC/C: every entry is positive
        (proper Markov), rows sum to one, the diagonal is the strictly largest entry of its
        row, and P(Default) strictly increases as the rating worsens (strict ordering).

    Args:
        tpm (np.ndarray) : Transition probability matrix, shape (8, 8).

    Returns:
        dict: {
            "all_positive"     : bool — all entries of rows AAA to CCC/C are positive,
            "row_sums_one"     : bool — every row sums to one,
            "diagonal_largest" : bool — diagonal is the strictly largest entry in each live row,
            "strict_ordering"  : bool — P(Default) strictly increases from AAA to CCC/C
        }
    """

    live = tpm[:-1]
    diagonal = np.diag(tpm)[:-1]
    off_max = np.where(np.eye(tpm.shape[0], dtype=bool)[:-1], -np.inf, live).max(axis=1)

    return {
        "all_positive": bool(np.all(live > 0)),
        "row_sums_one": bool(np.allclose(tpm.sum(axis=1), 1.0, atol=1e-8)),
        "diagonal_largest": bool(np.all(diagonal > off_max)),
        "strict_ordering": bool(np.all(np.diff(live[:, -1]) > 0))
    }

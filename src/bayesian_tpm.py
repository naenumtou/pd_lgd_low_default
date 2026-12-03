import numpy as np
import pandas as pd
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
        Dirichlet-multinomial marginal likelihood of the observed counts n_i given the
        prior probabilities alpha_i and the prior weight M:
        log L(M) = sum_j [lgamma(n_ij + M * alpha_ij) - lgamma(M * alpha_ij)]
                   + lgamma(M) - lgamma(N_i + M).
        The multinomial coefficient does not depend on M and is dropped, because only the
        location of the maximum over M matters.

    Args:
        m_value (float)      : Candidate prior weight M (Greater than or equal to 0).
        n_i (np.ndarray)     : Observed transition counts from rating i, shape (8,).
        alpha_i (np.ndarray) : Prior probabilities of row i, shape (8,).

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
        Searches an integer grid (Dense up to 500, log-spaced above) for the M that
        maximises the marginal likelihood. When prev_default_prob is given, candidates whose
        posterior P(Default) does not exceed that of the better rating are excluded, which
        enforces strict ordering of default probabilities. When the data agree with the
        prior, the likelihood keeps rising towards M = infinity, so a very large M* only
        means that the prior is fully trusted and its exact value is not identified.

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
    log_l = (gammaln(n_i[None, :] + a_ij) - gammaln(a_ij)).sum(axis = 1)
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
        Solves rows from the best rating down to the worst non-default rating. The
        posterior P(Default) of each solved row is passed to the next row as a lower bound,
        so default probabilities strictly increase as the rating worsens. The Default row is
        absorbing and receives M = 0.

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM in decimals, shape (8, 8).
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


def summarise_optimal_m(
    sample_counts: np.ndarray,
    prior_tpm: np.ndarray,
    optimal_m: np.ndarray,
    ratings: list
) -> pd.DataFrame:

    """
    Summarise M*, sample size, prior weight share and posterior default probability.

    Description:
        Shows for each non-default rating the number of observations N, the prior weight
        M*, the share of the posterior that comes from the prior, M* / (M* + N), and the
        resulting posterior P(Default).

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM in decimals, shape (8, 8).
        optimal_m (np.ndarray)     : Prior weights M* per row, shape (8,).
        ratings (list)             : Rating labels in order.

    Returns:
        pd.DataFrame: One row per non-default rating with columns "n_obs", "m_star",
        "prior_weight_pct" and "posterior_pd_pct".
    """

    totals = sample_counts[:-1].sum(axis = 1)
    m_live = optimal_m[:-1]
    posterior_pd = (prior_tpm[:-1, -1] * m_live + sample_counts[:-1, -1]) / (m_live + totals)

    return pd.DataFrame({
        "n_obs": totals.astype(int),
        "m_star": m_live.astype(np.int64),
        "prior_weight_pct": np.round(m_live / (m_live + totals) * 100, 2),
        "posterior_pd_pct": np.round(posterior_pd * 100, 4)
    }, index = pd.Index(ratings[:-1], name = "from_rating"))


def compute_posterior_tpm(
    sample_counts: np.ndarray,
    prior_tpm: np.ndarray,
    optimal_m: np.ndarray
) -> np.ndarray:

    """
    Compute the posterior TPM as the expected value of the Dirichlet posterior.

    Description:
        Applies pi(i, j) = (alpha(i, j) * M_i + n(i, j)) / (M_i + N_i) row by row, which is a
        weighted average of the prior and the observed proportions with weight
        M_i / (M_i + N_i) on the prior. The Default row is set to the absorbing state.

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM in decimals, shape (8, 8).
        optimal_m (np.ndarray)     : Prior weights M* per row, shape (8,).

    Returns:
        np.ndarray: Posterior TPM, shape (8, 8).
    """

    posterior = np.zeros_like(prior_tpm, dtype = float)
    m_live = optimal_m[:-1, None]
    n_live = sample_counts[:-1]
    totals = n_live.sum(axis = 1, keepdims = True)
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
        Computes Q = ln(P) / h with the matrix logarithm. The result is an exact generator
        only if all off-diagonal entries are non-negative, which fails whenever the TPM
        contains zero probabilities.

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
        Computes P = exp(h * Q) with the matrix exponential. An exact generator guarantees a
        proper Markov transition matrix.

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

    off_diagonal = generator[~np.eye(generator.shape[0], dtype = bool)]
    return bool(np.all(off_diagonal >= -tol) and np.all(np.abs(generator.sum(axis = 1)) <= tol))


def diagonal_adjustment(
    generator: np.ndarray
) -> np.ndarray:

    """
    Adjust a generator to an exact generator through the diagonal.

    Description:
        Negative off-diagonal entries are set to zero, other off-diagonal entries are kept,
        and each diagonal entry is reset to the negative sum of its off-diagonal entries so
        that every row sums to zero. The whole correction is absorbed by the diagonal.

    Args:
        generator (np.ndarray) : Raw generator matrix, shape (8, 8).

    Returns:
        np.ndarray: Exact generator matrix, shape (8, 8).
    """

    adjusted = np.maximum(generator, 0.0)
    np.fill_diagonal(adjusted, 0.0)
    np.fill_diagonal(adjusted, -adjusted.sum(axis = 1))
    return adjusted


def weighted_adjustment(
    generator: np.ndarray
) -> np.ndarray:

    """
    Adjust a generator to an exact generator by weighting the correction across the row.

    Description:
        Negative off-diagonal entries are set to zero giving q*, then every entry is reduced
        by |q*(i, j)| * sum_s q*(i, s) / sum_s |q*(i, s)|. The correction is shared by the
        diagonal and the positive off-diagonal entries in proportion to their size. Rows with
        no mass (Default) are left unchanged.

    Args:
        generator (np.ndarray) : Raw generator matrix, shape (8, 8).

    Returns:
        np.ndarray: Exact generator matrix, shape (8, 8).
    """

    q_star = generator.copy()
    off_diagonal = ~np.eye(generator.shape[0], dtype = bool)
    q_star[off_diagonal & (q_star < 0)] = 0.0

    numerator = q_star.sum(axis = 1, keepdims = True)
    denominator = np.abs(q_star).sum(axis = 1, keepdims = True)
    denominator[denominator == 0] = 1.0
    return q_star - np.abs(q_star) * numerator / denominator


def check_tpm_properties(
    tpm: np.ndarray
) -> dict:

    """
    Check the theoretical properties required of a credit-rating TPM.

    Description:
        Uses the non-default rows: every entry is positive (Proper Markov), rows sum to one,
        the diagonal is the strictly largest entry of its row, and P(Default) strictly
        increases as the rating worsens (Strict ordering).

    Args:
        tpm (np.ndarray) : Transition probability matrix, shape (8, 8).

    Returns:
        dict: {
            "all_positive"     : bool — all entries of the non-default rows are positive,
            "row_sums_one"     : bool — every row sums to one,
            "diagonal_largest" : bool — diagonal is the strictly largest entry in each non-default row,
            "strict_ordering"  : bool — P(Default) strictly increases as the rating worsens
        }
    """

    live = tpm[:-1]
    diagonal = np.diag(tpm)[:-1]
    off_max = np.where(np.eye(tpm.shape[0], dtype = bool)[:-1], -np.inf, live).max(axis = 1)

    return {
        "all_positive": bool(np.all(live > 0)),
        "row_sums_one": bool(np.allclose(tpm.sum(axis = 1), 1.0, atol = 1e-8)),
        "diagonal_largest": bool(np.all(diagonal > off_max)),
        "strict_ordering": bool(np.all(np.diff(live[:, -1]) > 0))
    }


def compare_tpm_properties(
    tpms: dict
) -> pd.DataFrame:

    """
    Tabulate the theoretical property checks of several TPMs.

    Description:
        Runs check_tpm_properties on every TPM and puts the results side by side.

    Args:
        tpms (dict) : Mapping from a label to a TPM, shape (8, 8) each.

    Returns:
        pd.DataFrame: One column per TPM and one row per property.
    """

    return pd.DataFrame({name: check_tpm_properties(tpm) for name, tpm in tpms.items()})

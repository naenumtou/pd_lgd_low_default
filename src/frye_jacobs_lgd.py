import numpy as np
import pandas as pd
from scipy.stats import norm


def lgd_risk_index(
    pd_ttc: np.ndarray,
    elgd: float,
    rho: np.ndarray
) -> np.ndarray:

    """
    Compute the LGD risk index k of each rating.

    Description:
        The default rate and the loss rate follow comonotonic Vasicek distributions with the
        same correlation. With expected loss EL = PD * ELGD, the LGD risk index is
        k = (Phi^-1(PD) - Phi^-1(EL)) / sqrt(1 - rho). It fully determines the LGD function
        and needs no parameter fitted to LGD data.

    Args:
        pd_ttc (np.ndarray) : TTC one-year default probability per rating in decimals.
        elgd (float)        : Expected (Long-run, default-weighted) LGD in decimals.
        rho (np.ndarray)    : Asset correlation per rating in decimals.

    Returns:
        np.ndarray: LGD risk index per rating.
    """

    expected_loss = pd_ttc * elgd
    return (norm.ppf(pd_ttc) - norm.ppf(expected_loss)) / np.sqrt(1 - rho)


def conditional_lgd(
    cdr: np.ndarray,
    k: np.ndarray
) -> np.ndarray:

    """
    Compute the conditionally expected LGD from the conditionally expected default rate.

    Description:
        Applies the LGD function cLGD = Phi(Phi^-1(cDR) - k) / cDR. A higher default rate
        gives a higher LGD with a moderate sensitivity. Averaged over the cycle and weighted
        by the default rate, cLGD returns ELGD.

    Args:
        cdr (np.ndarray) : Conditionally expected default rate in decimals.
        k (np.ndarray)   : LGD risk index, broadcastable with cdr.

    Returns:
        np.ndarray: Conditionally expected LGD in decimals.
    """

    return norm.cdf(norm.ppf(cdr) - k) / cdr


def conditional_default_rate(
    yearly_tpm: dict,
    n_years: int
) -> np.ndarray:

    """
    Take the one-year conditional default rate of each rating for the forecast years.

    Description:
        The Default column of the PiT TPM of year t is the conditionally expected default rate
        of each starting rating in that year.

    Args:
        yearly_tpm (dict) : Year number to the TPM used in that year (From the lifetime PD notebook).
        n_years (int)     : Number of forecast years.

    Returns:
        np.ndarray: Conditional default rate, shape (n_ratings, n_years).
    """

    return np.column_stack([yearly_tpm[year][:-1, -1] for year in range(1, n_years + 1)])


def lgd_term_structure(
    pd_ttc: np.ndarray,
    rho: np.ndarray,
    cdr: np.ndarray,
    elgd: dict,
    ratings: list,
    years: int = 10
) -> pd.DataFrame:

    """
    Build the LGD term structure by seniority and rating.

    Description:
        Within the forecast horizon the LGD of year t is cLGD at the conditional default rate
        of that year. After the horizon the economy is unknown and the LGD reverts to ELGD,
        the average of cLGD over the cycle (Mean reversion), consistent with the use of the
        TTC TPM for PD.

    Args:
        pd_ttc (np.ndarray) : TTC one-year default probability per rating, shape (n_ratings,).
        rho (np.ndarray)    : Asset correlation per rating, shape (n_ratings,).
        cdr (np.ndarray)    : Conditional default rate, shape (n_ratings, n_forecast).
        elgd (dict)         : Seniority to expected LGD in decimals.
        ratings (list)      : Non-default rating labels in order.
        years (int)         : Lifetime horizon in years (Default: 10).

    Returns:
        pd.DataFrame: LGD in decimals indexed by (seniority, rating) with one column per year.
    """

    n_forecast = cdr.shape[1]
    frames = []
    for seniority, value in elgd.items():
        k = lgd_risk_index(pd_ttc, value, rho)
        lgd = np.full((len(ratings), years), value)
        lgd[:, :n_forecast] = conditional_lgd(cdr, k[:, None])
        frames.append(pd.DataFrame(lgd, index = ratings, columns = range(1, years + 1)).assign(seniority = seniority))

    result = pd.concat(frames).rename_axis("rating").reset_index().set_index(["seniority", "rating"])
    result.columns.name = "year"
    return result


def summarise_risk_index(
    pd_ttc: np.ndarray,
    rho: np.ndarray,
    elgd: dict,
    ratings: list
) -> pd.DataFrame:

    """
    Tabulate the LGD risk index k by rating and seniority.

    Description:
        One column per seniority. A larger k means a lower LGD relative to the default rate.

    Args:
        pd_ttc (np.ndarray) : TTC one-year default probability per rating.
        rho (np.ndarray)    : Asset correlation per rating.
        elgd (dict)         : Seniority to expected LGD in decimals.
        ratings (list)      : Non-default rating labels in order.

    Returns:
        pd.DataFrame: LGD risk index, one row per rating and one column per seniority.
    """

    return pd.DataFrame(
        {seniority: lgd_risk_index(pd_ttc, value, rho) for seniority, value in elgd.items()},
        index = pd.Index(ratings, name = "rating")
    ).round(4)

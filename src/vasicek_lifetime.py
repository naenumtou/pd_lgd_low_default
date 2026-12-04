import numpy as np
import pandas as pd
from scipy.stats import norm


def basel_correlation(
    pd_ttc: np.ndarray
) -> np.ndarray:

    """
    Compute the asset correlation of each rating with the Basel corporate formula.

    Description:
        Uses the formula for corporate, sovereign and bank exposures:
        rho = 0.12 * w + 0.24 * (1 - w), with w = (1 - exp(-50 * PD)) / (1 - exp(-50)).
        Low PDs receive a correlation close to 24% and high PDs close to 12%, so each
        rating has its own correlation. It is recomputed whenever the TTC TPM changes.

    Args:
        pd_ttc (np.ndarray) : TTC one-year default probability per rating in decimals.

    Returns:
        np.ndarray: Asset correlation per rating in decimals.
    """

    weight = (1 - np.exp(-50 * pd_ttc)) / (1 - np.exp(-50))
    return 0.12 * weight + 0.24 * (1 - weight)


def forecast_cf(
    model: object,
    mev: pd.DataFrame,
    std_params: pd.DataFrame,
    start: str,
    end: str
) -> dict:

    """
    Forecast the standardized cycle factor CF' and average it to a yearly basis.

    Description:
        Takes the MEVs of the model on quarter-end dates between start and end, standardizes
        them with the means and standard deviations of the modelling window, and predicts
        CF' = sum_k beta_k * X'_k with a zero intercept. The quarterly forecasts are averaged
        per calendar year to match the one-year TPM. A positive CF' means a default rate
        above its long-run mean.

    Args:
        model (object)            : Fitted OLS model of the CF regression.
        mev (pd.DataFrame)        : Transformed MEVs indexed by month-end date.
        std_params (pd.DataFrame) : Means and standard deviations per MEV from the CF model.
        start (str)               : First forecast date, e.g. "2020-03-31".
        end (str)                 : Last forecast date, e.g. "2022-12-31".

    Returns:
        dict: {
            "quarterly" : pd.Series — CF' per quarter-end date,
            "yearly"    : pd.Series — CF' averaged per calendar year
        }
    """

    variables = [v for v in model.params.index if v != "const"]
    window = mev.loc[start:end, variables]
    window = window[window.index.month % 3 == 0]  # Quarter-end dates as in the training data

    standardized = (window - std_params.loc[variables, "mean"]) / std_params.loc[variables, "std"]
    quarterly = pd.Series(
        standardized.to_numpy() @ model.params[variables].to_numpy(),
        index = standardized.index,
        name = "cf_std"
    )
    yearly = quarterly.groupby(quarterly.index.year).mean()
    yearly.index.name = "year"
    return {"quarterly": quarterly, "yearly": yearly}


def pit_matrix(
    ttc_tpm: np.ndarray,
    rho: np.ndarray,
    cf_std: float
) -> np.ndarray:

    """
    Shift a TTC TPM to a point-in-time TPM with the Vasicek single-factor model.

    Description:
        For each non-default row i the probability of ending in rating j or worse is shifted:
        P_PiT(i, >= j) = Phi((Phi^-1(P_TTC(i, >= j)) + sqrt(rho_i) * CF') / sqrt(1 - rho_i)).
        The default column receives the Vasicek PiT PD and the migration columns move in the
        same direction, so a positive CF' raises downgrades and defaults and lowers upgrades.
        Rows still sum to one. With CF' = 0 and rho = 0 the TTC matrix is returned. The
        Default row stays absorbing.

    Args:
        ttc_tpm (np.ndarray) : TTC TPM in decimals with ratings ordered from best to Default, shape (8, 8).
        rho (np.ndarray)     : Asset correlation per non-default rating, shape (7,).
        cf_std (float)       : Standardized cycle factor CF' of the year.

    Returns:
        np.ndarray: PiT TPM, shape (8, 8).
    """

    live = ttc_tpm[:-1]

    # Probability of ending in rating j or worse
    tail = np.clip(np.cumsum(live[:, ::-1], axis = 1)[:, ::-1], 0.0, 1.0)

    # Vasicek shift of every threshold of the row
    sqrt_rho = np.sqrt(rho)[:, None]
    tail_pit = norm.cdf((norm.ppf(tail) + sqrt_rho * cf_std) / np.sqrt(1 - rho)[:, None])
    tail_pit[:, 0] = 1.0  # Any rating or worse is certain

    # Back to the probability of each rating
    pit = np.zeros_like(ttc_tpm, dtype = float)
    pit[:-1, :-1] = tail_pit[:, :-1] - tail_pit[:, 1:]
    pit[:-1, -1] = tail_pit[:, -1]
    pit[-1, -1] = 1.0  # Default is an absorbing state
    return pit


def lifetime_pd(
    ttc_tpm: np.ndarray,
    rho: np.ndarray,
    cf_yearly: np.ndarray,
    ratings: list,
    years: int = 10
) -> dict:

    """
    Compute the cumulative lifetime PD by chaining yearly PiT TPMs.

    Description:
        Year t uses the PiT TPM shifted with the CF' forecast of that year. After the
        forecast horizon the TTC TPM itself is used (Mean reversion): CF' is unknown, and the
        average of the PiT TPM over all CF' is the TTC TPM. The cumulative TPM over h years is
        P(h) = P_1 * P_2 * ... * P_h and its Default column is the cumulative PD of each
        starting rating. An empty cf_yearly gives the TTC lifetime PD.

    Args:
        ttc_tpm (np.ndarray)   : TTC TPM in decimals, shape (8, 8).
        rho (np.ndarray)       : Asset correlation per non-default rating, shape (7,).
        cf_yearly (np.ndarray) : CF' forecast per year, shape (n_forecast,).
        ratings (list)         : Rating labels in order.
        years (int)            : Lifetime horizon in years (Default: 10).

    Returns:
        dict: {
            "cumulative_pd" : pd.DataFrame — cumulative PD, one row per starting rating and one column per year,
            "pit_tpm"       : dict         — year number to the TPM used in that year
        }
    """

    cumulative = np.eye(ttc_tpm.shape[0])
    pit_by_year = {}
    cum_pd = []

    for year in range(1, years + 1):
        if year <= len(cf_yearly):
            yearly_tpm = pit_matrix(ttc_tpm, rho, cf_yearly[year - 1])
        else:
            yearly_tpm = ttc_tpm.copy()  # Mean reversion to TTC after the forecast horizon
        cumulative = cumulative @ yearly_tpm
        pit_by_year[year] = yearly_tpm
        cum_pd.append(cumulative[:-1, -1])

    frame = pd.DataFrame(
        np.column_stack(cum_pd),
        index = pd.Index(ratings[:-1], name = "Rating"),
        columns = range(1, years + 1)
    )
    frame.columns.name = "year"
    return {"cumulative_pd": frame, "pit_tpm": pit_by_year}


def summarise_correlation(
    ttc_tpm: np.ndarray,
    rho: np.ndarray,
    ratings: list
) -> pd.DataFrame:

    """
    Tabulate the TTC default probability and the asset correlation per rating.

    Description:
        Shows both in percent with 4 decimals for the non-default ratings.

    Args:
        ttc_tpm (np.ndarray) : TTC TPM in decimals, shape (8, 8).
        rho (np.ndarray)     : Asset correlation per non-default rating, shape (7,).
        ratings (list)       : Rating labels in order.

    Returns:
        pd.DataFrame: One row per non-default rating with columns "pd_ttc_pct" and "rho_pct".
    """

    return pd.DataFrame({
        "pd_ttc_pct": np.round(ttc_tpm[:-1, -1] * 100, 4),
        "rho_pct": np.round(rho * 100, 4)
    }, index = pd.Index(ratings[:-1], name = "Rating"))

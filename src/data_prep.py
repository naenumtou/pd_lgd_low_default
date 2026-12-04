import pickle

import numpy as np
import pandas as pd


def load_rating_data(
    raw_dir: str,
    prior_file: str = "sp_rating.csv",
    count_file: str = "tris_count.csv"
) -> dict:

    """
    Load the prior TPM and the sample transition counts from csv files.

    Description:
        Reads the S&P Global TPM (in percent) used as the Dirichlet prior and the TRIS
        transition counts used as the sample. The prior is converted to decimals. Both
        files must share the same rating labels in the same order.

    Args:
        raw_dir (str)    : Folder that holds the raw csv files.
        prior_file (str) : File name of the prior TPM in percent (Default: "sp_rating.csv").
        count_file (str) : File name of the transition counts (Default: "tris_count.csv").

    Returns:
        dict: {
            "ratings"    : list       — rating labels in order, last one is the default state,
            "prior_tpm"  : np.ndarray — prior TPM in decimals, shape (8, 8),
            "counts"     : np.ndarray — observed transition counts, shape (8, 8)
        }
    """

    prior_pct = pd.read_csv(f"{raw_dir}/{prior_file}", index_col = 0)
    counts_df = pd.read_csv(f"{raw_dir}/{count_file}", index_col = 0)

    # Rating labels must agree between the two sources
    if list(prior_pct.index) != list(counts_df.index):
        raise ValueError("Rating labels of the prior and the counts do not match")

    return {
        "ratings": list(prior_pct.index),
        "prior_tpm": prior_pct.to_numpy(dtype = float) / 100.0,
        "counts": counts_df.to_numpy(dtype = float)
    }


def summarise_input_data(
    counts: np.ndarray,
    ratings: list
) -> pd.DataFrame:

    """
    Summarise the number of observations per rating.

    Description:
        Counts the transitions that start from each rating. The Default row is absorbing
        and carries no observations.

    Args:
        counts (np.ndarray) : Observed transition counts, shape (8, 8).
        ratings (list)      : Rating labels in order.

    Returns:
        pd.DataFrame: One row per rating with columns "n_obs" and "n_default".
    """

    return pd.DataFrame({
        "n_obs": counts.sum(axis = 1).astype(int),
        "n_default": counts[:, -1].astype(int)
    }, index = pd.Index(ratings, name = "Rating"))


def matrix_to_dataframe(
    matrix: np.ndarray,
    ratings: list,
    scale: float = 100.0,
    decimals: int = 4
) -> pd.DataFrame:

    """
    Convert a rating matrix into a labelled DataFrame.

    Description:
        Uses the rating labels for both the index (rating at start of year) and the columns
        (rating at end of year). Probabilities are shown in percent by default.

    Args:
        matrix (np.ndarray) : Matrix to display, shape (8, 8).
        ratings (list)      : Rating labels in order.
        scale (float)       : Multiplier applied before rounding (Default: 100.0).
        decimals (int)      : Number of decimals (Default: 4).

    Returns:
        pd.DataFrame: Labelled matrix.
    """

    frame = pd.DataFrame(matrix * scale, index = ratings, columns = ratings)
    frame.index.name = "Rating"
    return frame.round(decimals)


def save_matrix_parquet(
    matrix: np.ndarray,
    ratings: list,
    path: str
) -> None:

    """
    Save a rating matrix as a parquet file.

    Description:
        Stores the matrix at full precision with the starting rating as the first column.
        Uses the pyarrow engine.

    Args:
        matrix (np.ndarray) : Matrix to save, shape (8, 8).
        ratings (list)      : Rating labels in order.
        path (str)          : Output path ending with .parquet.

    Returns:
        None: The file is written to disk.
    """

    frame = pd.DataFrame(matrix, index = ratings, columns = ratings)
    frame.index.name = "Rating"
    frame.reset_index().to_parquet(path, engine = "pyarrow", index = False)


def load_npl_ratio(
    path: str,
    segment: str
) -> pd.Series:

    """
    Load the NPL ratio of one segment as a month-end time series.

    Description:
        The source file is dated at the first day of the month, while the MEVs are dated at
        month end. Dates are moved to month end so the two sources align. Periods without an
        NPL ratio are dropped.

    Args:
        path (str)    : Path of the NPL ratio csv file.
        segment (str) : Segment to keep, e.g. "ThaiBanks".

    Returns:
        pd.Series: NPL ratio in decimals indexed by month-end date.
    """

    npl = pd.read_csv(path)
    npl = npl[npl["Segment"] == segment].dropna(subset = ["NPLRatio"])
    index = pd.to_datetime(npl["Date"]) + pd.offsets.MonthEnd(0)
    return pd.Series(npl["NPLRatio"].to_numpy(), index = pd.DatetimeIndex(index, name = "Date"), name = "npl_ratio")


def load_mev_data(
    path: str
) -> pd.DataFrame:

    """
    Load the monthly macroeconomic variables.

    Description:
        Drops the calendar helper columns and indexes the data by month-end date.

    Args:
        path (str) : Path of the MEV csv file.

    Returns:
        pd.DataFrame: One column per MEV indexed by month-end date.
    """

    mev = pd.read_csv(path, encoding = "utf-8-sig")
    mev = mev.drop(columns = ["Year", "Quarter", "Month"])
    mev["Date"] = pd.to_datetime(mev["Date"])
    return mev.set_index("Date")


def save_pickle(
    obj: object,
    path: str
) -> None:

    """
    Save any python object as a pickle file.

    Description:
        Used for model objects that are reused by other notebooks.

    Args:
        obj (object) : Object to save.
        path (str)   : Output path ending with .pkl.

    Returns:
        None: The file is written to disk.
    """

    with open(path, "wb") as file:
        pickle.dump(obj, file)


def load_matrix_parquet(
    path: str
) -> dict:

    """
    Load a rating matrix saved with save_matrix_parquet.

    Description:
        Reads the parquet file and splits it into the rating labels and the matrix values.

    Args:
        path (str) : Path of the parquet file.

    Returns:
        dict: {
            "ratings" : list       — rating labels in order,
            "matrix"  : np.ndarray — matrix values, shape (8, 8)
        }
    """

    frame = pd.read_parquet(path, engine = "pyarrow").set_index("Rating")
    return {"ratings": list(frame.index), "matrix": frame.to_numpy(dtype = float)}


def load_pickle(
    path: str
) -> object:

    """
    Load any python object from a pickle file.

    Description:
        Used for model objects saved by earlier notebooks.

    Args:
        path (str) : Path of the pickle file.

    Returns:
        object: The loaded object.
    """

    with open(path, "rb") as file:
        return pickle.load(file)


def to_percent(
    frame: pd.DataFrame,
    decimals: int = 4
) -> pd.DataFrame:

    """
    Express a table of probabilities in percent.

    Description:
        Multiplies every value by 100 and rounds for display.

    Args:
        frame (pd.DataFrame) : Table of probabilities in decimals.
        decimals (int)       : Number of decimals (Default: 4).

    Returns:
        pd.DataFrame: Table in percent.
    """

    return (frame * 100).round(decimals)

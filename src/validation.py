import numpy as np
import pandas as pd

from src.bayesian_tpm import check_tpm_properties

# Published results of Khanthavit (2011), used only to validate this implementation
PAPER_TABLE_4_M = np.array([22, 461734989, 146, 76, 15, 35, 643219, 0], dtype=float)

PAPER_TABLE_5 = np.array([
    [85.6912, 13.8214, 0.3509, 0.0325, 0.0520, 0.0195, 0.0325, 0.0000],
    [0.5942, 90.1491, 8.5166, 0.5525, 0.0625, 0.0834, 0.0208, 0.0208],
    [0.0149, 2.8984, 92.8951, 3.7059, 0.1417, 0.0634, 0.0075, 0.2731],
    [0.0024, 0.0315, 6.2529, 87.7311, 2.7493, 0.7550, 0.0363, 2.4415],
    [0.0119, 0.0238, 0.1010, 10.2428, 77.1272, 4.3351, 0.4513, 7.7070],
    [0.0000, 0.0429, 0.1500, 0.2464, 5.8713, 78.4592, 7.4919, 7.7383],
    [0.0000, 0.0000, 0.2222, 0.3274, 0.9706, 15.2029, 51.2454, 32.0314],
    [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 100.0000]
]) / 100.0

PAPER_TABLE_6 = np.array([
    [-0.154960, 0.157388, -0.003415, -0.000032, 0.000581, 0.000099, 0.000454, -0.000114],
    [0.006761, -0.105718, 0.093049, 0.004248, 0.000573, 0.000903, 0.000240, -0.000055],
    [0.000059, 0.031723, -0.076555, 0.040983, 0.000954, 0.000515, 0.000061, 0.002261],
    [0.000024, -0.000771, 0.069439, -0.134326, 0.033125, 0.008218, -0.000075, 0.024366],
    [0.000144, 0.000315, -0.003249, 0.124788, -0.263991, 0.055017, 0.003659, 0.083317],
    [-0.000007, 0.000478, 0.001667, -0.001876, 0.075492, -0.256994, 0.118277, 0.062964],
    [0.000000, -0.000113, 0.002832, 0.004244, 0.005620, 0.240124, -0.684953, 0.432247],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
])

PAPER_TABLE_7 = np.array([
    [-0.156721, 0.155600, 0.0, 0.0, 0.000574, 0.000098, 0.000449, 0.0],
    [0.006759, -0.105746, 0.093024, 0.004247, 0.000573, 0.000902, 0.000240, 0.0],
    [0.000059, 0.031723, -0.076555, 0.040983, 0.000954, 0.000515, 0.000061, 0.002261],
    [0.000024, 0.0, 0.069221, -0.134748, 0.033021, 0.008192, 0.0, 0.024290],
    [0.000143, 0.000313, 0.0, 0.124025, -0.265605, 0.054681, 0.003637, 0.082807],
    [0.0, 0.000476, 0.001661, 0.0, 0.075216, -0.257932, 0.117845, 0.062734],
    [0.0, 0.0, 0.002832, 0.004243, 0.005620, 0.240104, -0.685010, 0.432211],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
])

PAPER_TABLE_8 = np.array([
    [85.5400, 13.6570, 0.6477, 0.0410, 0.0516, 0.0193, 0.0321, 0.0113],
    [0.5935, 90.1462, 8.5154, 0.5523, 0.0624, 0.0833, 0.0208, 0.0260],
    [0.0149, 2.8998, 92.8949, 3.7051, 0.1414, 0.0633, 0.0076, 0.2730],
    [0.0026, 0.0997, 6.2398, 87.6931, 2.7378, 0.7523, 0.0411, 2.4336],
    [0.0118, 0.0321, 0.3726, 10.1796, 77.0000, 4.3030, 0.4477, 7.6533],
    [0.0006, 0.0434, 0.1650, 0.3977, 5.8448, 78.3813, 7.4604, 7.7069],
    [0.0001, 0.0079, 0.2242, 0.3428, 0.9676, 15.1932, 51.2391, 32.0250],
    [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 100.0000]
]) / 100.0

PAPER_TABLE_9 = np.array([
    [-0.158522, 0.157388, 0.0, 0.0, 0.000581, 0.000099, 0.000454, 0.0],
    [0.006761, -0.105773, 0.093049, 0.004248, 0.000573, 0.000903, 0.000240, 0.0],
    [0.000059, 0.031723, -0.076555, 0.040983, 0.000954, 0.000515, 0.000061, 0.002261],
    [0.000024, 0.0, 0.069439, -0.135172, 0.033125, 0.008218, 0.0, 0.024366],
    [0.000144, 0.000315, 0.0, 0.124788, -0.267240, 0.055017, 0.003659, 0.083317],
    [0.0, 0.000478, 0.001667, 0.0, 0.075492, -0.258878, 0.118277, 0.062964],
    [0.0, 0.0, 0.002832, 0.004244, 0.005620, 0.240124, -0.685066, 0.432247],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
])

PAPER_TABLE_10 = np.array([
    [85.3866, 13.8015, 0.6549, 0.0415, 0.0521, 0.0196, 0.0324, 0.0114],
    [0.5931, 90.1443, 8.5175, 0.5524, 0.0625, 0.0833, 0.0209, 0.0261],
    [0.0149, 2.8997, 92.8953, 3.7044, 0.1415, 0.0634, 0.0076, 0.2732],
    [0.0026, 0.1000, 6.2582, 87.6578, 2.7438, 0.7546, 0.0414, 2.4416],
    [0.0119, 0.0323, 0.3758, 10.2320, 76.8774, 4.3242, 0.4509, 7.6956],
    [0.0006, 0.0436, 0.1656, 0.4011, 5.8588, 78.3127, 7.4840, 7.7337],
    [0.0001, 0.0079, 0.2243, 0.3432, 0.9691, 15.1868, 51.2391, 32.0295],
    [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 100.0000]
]) / 100.0


def summarise_optimal_m(
    sample_counts: np.ndarray,
    prior_tpm: np.ndarray,
    optimal_m: np.ndarray,
    ratings: list
) -> pd.DataFrame:

    """
    Summarise M*, sample size and posterior default probability per rating.

    Description:
        Puts the estimated M* next to the value reported in Table 4 of the paper. Large M*
        values mean the prior dominates, and their exact size is not identified because the
        marginal likelihood is flat to numerical precision.

    Args:
        sample_counts (np.ndarray) : Observed transition counts, shape (8, 8).
        prior_tpm (np.ndarray)     : Prior TPM in decimals, shape (8, 8).
        optimal_m (np.ndarray)     : Estimated prior weights, shape (8,).
        ratings (list)             : Rating labels in order.

    Returns:
        pd.DataFrame: One row per rating from AAA to CCC/C with columns "n_obs", "m_star",
        "paper_m_star" and "posterior_pd_pct".
    """

    totals = sample_counts[:-1].sum(axis=1)
    m_live = optimal_m[:-1]
    posterior_pd = (prior_tpm[:-1, -1] * m_live + sample_counts[:-1, -1]) / (m_live + totals)

    return pd.DataFrame({
        "n_obs": totals.astype(int),
        "m_star": m_live.astype(np.int64),
        "paper_m_star": PAPER_TABLE_4_M[:-1].astype(np.int64),
        "posterior_pd_pct": np.round(posterior_pd * 100, 4)
    }, index=pd.Index(ratings[:-1], name="from_rating"))


def compare_with_reference(
    computed: np.ndarray,
    reference: np.ndarray,
    scale: float = 100.0
) -> dict:

    """
    Compare a computed matrix with the matrix printed in the paper.

    Description:
        Returns the element-wise absolute difference and its maximum. Probabilities are
        scaled to percentage points by default and generators should use scale = 1.

    Args:
        computed (np.ndarray)  : Matrix computed in this project, shape (8, 8).
        reference (np.ndarray) : Matrix printed in the paper, shape (8, 8).
        scale (float)          : Multiplier applied to the difference (Default: 100.0).

    Returns:
        dict: {
            "max_abs_diff" : float      — largest absolute difference after scaling,
            "diff"         : np.ndarray — element-wise absolute difference after scaling
        }
    """

    diff = np.abs(computed - reference) * scale
    return {"max_abs_diff": float(diff.max()), "diff": diff}


def build_validation_table(
    items: list
) -> pd.DataFrame:

    """
    Build one summary table of comparisons against the paper.

    Description:
        Each item names a comparison and carries the computed matrix, the paper matrix, the
        scale and the unit label. Paper values are printed with 4 decimals in percent or 6
        decimals for generators, so differences near that rounding level are expected.

    Args:
        items (list) : List of dicts with keys "name", "computed", "reference", "scale", "unit".

    Returns:
        pd.DataFrame: One row per comparison with columns "max_abs_diff" and "unit".
    """

    rows = []
    for item in items:
        result = compare_with_reference(item["computed"], item["reference"], item["scale"])
        rows.append({
            "comparison": item["name"],
            "max_abs_diff": result["max_abs_diff"],
            "unit": item["unit"]
        })
    return pd.DataFrame(rows).set_index("comparison")


def validate_against_paper(
    posterior_tpm: np.ndarray,
    generator_raw: np.ndarray,
    generator_wa: np.ndarray,
    final_tpm_wa: np.ndarray,
    generator_da: np.ndarray,
    final_tpm_da: np.ndarray
) -> pd.DataFrame:

    """
    Compare every intermediate and final matrix with Tables 5 to 10 of the paper.

    Description:
        Pairs the matrices from equations (9.1)-(9.2) with Tables 7 and 8, and the
        matrices from equations (8.1)-(8.2) with Tables 9 and 10. This is the pairing that
        reproduces the printed numbers; the paper labels the two formula sets the other
        way round.

    Args:
        posterior_tpm (np.ndarray) : Posterior TPM, compared with Table 5.
        generator_raw (np.ndarray) : Raw generator, compared with Table 6.
        generator_wa (np.ndarray)  : Generator from equations (9.1)-(9.2), compared with Table 7.
        final_tpm_wa (np.ndarray)  : Final TPM from equations (9.1)-(9.2), compared with Table 8.
        generator_da (np.ndarray)  : Generator from equations (8.1)-(8.2), compared with Table 9.
        final_tpm_da (np.ndarray)  : Final TPM from equations (8.1)-(8.2), compared with Table 10.

    Returns:
        pd.DataFrame: One row per comparison with columns "max_abs_diff" and "unit".
    """

    return build_validation_table([
        {"name": "Posterior TPM vs Table 5", "computed": posterior_tpm, "reference": PAPER_TABLE_5, "scale": 100.0, "unit": "pct points"},
        {"name": "Raw generator vs Table 6", "computed": generator_raw, "reference": PAPER_TABLE_6, "scale": 1.0, "unit": "raw"},
        {"name": "Generator eq. 9 vs Table 7", "computed": generator_wa, "reference": PAPER_TABLE_7, "scale": 1.0, "unit": "raw"},
        {"name": "Final TPM eq. 9 vs Table 8", "computed": final_tpm_wa, "reference": PAPER_TABLE_8, "scale": 100.0, "unit": "pct points"},
        {"name": "Generator eq. 8 vs Table 9", "computed": generator_da, "reference": PAPER_TABLE_9, "scale": 1.0, "unit": "raw"},
        {"name": "Final TPM eq. 8 vs Table 10", "computed": final_tpm_da, "reference": PAPER_TABLE_10, "scale": 100.0, "unit": "pct points"}
    ])


def validate_label_swap(
    final_tpm_wa: np.ndarray,
    final_tpm_da: np.ndarray
) -> pd.DataFrame:

    """
    Show the cross-check that exposes the formula label swap in the paper.

    Description:
        Compares the final TPM from equations (8.1)-(8.2) with Table 8, and the final TPM
        from equations (9.1)-(9.2) with Table 10. These differences are clearly larger than
        the rounding level, which confirms that Tables 8 and 10 belong to the pairing used
        in validate_against_paper.

    Args:
        final_tpm_wa (np.ndarray) : Final TPM from equations (9.1)-(9.2).
        final_tpm_da (np.ndarray) : Final TPM from equations (8.1)-(8.2).

    Returns:
        pd.DataFrame: One row per comparison with columns "max_abs_diff" and "unit".
    """

    return build_validation_table([
        {"name": "Final TPM eq. 8 vs Table 8", "computed": final_tpm_da, "reference": PAPER_TABLE_8, "scale": 100.0, "unit": "pct points"},
        {"name": "Final TPM eq. 9 vs Table 10", "computed": final_tpm_wa, "reference": PAPER_TABLE_10, "scale": 100.0, "unit": "pct points"}
    ])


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

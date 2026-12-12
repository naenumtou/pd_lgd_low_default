import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.stats import norm, t
from statsmodels.stats.diagnostic import spec_white
from statsmodels.stats.stattools import durbin_watson
from varclushi_opt import VarClusHi_Opt

from src.stats_testing import vif_test, ad_test, coint_test, back_testing, out_sample_test


def _expand_config(
    cols: pd.Index,
    base_func: callable,
    mev_config: pd.DataFrame
) -> pd.DataFrame:

    """
    Carry the type, expected sign and group of a base MEV over to its transformed columns.

    Description:
        A transformed variable such as "GDP_MA3M" keeps the expected sign and the group of
        "GDP". Each transformed column is mapped to its base name by base_func and the base row
        is copied with the new name. The output follows the order of cols.

    Args:
        cols (pd.Index)           : Transformed column names.
        base_func (callable)      : Maps a transformed name to its base name.
        mev_config (pd.DataFrame) : Table with columns "mev", "type", "sign" and "group".

    Returns:
        pd.DataFrame: One row per transformed column with columns "mev", "type", "sign" and "group".
    """

    base = mev_config.set_index("mev")
    expanded = base.loc[[base_func(col) for col in cols]].reset_index(drop = True)
    expanded.insert(0, "mev", list(cols))
    return expanded


def build_mev_config(
    mev_type: dict,
    mev_sign: dict
) -> pd.DataFrame:

    """
    Build the MEV configuration table from dictionaries keyed by MEV name.

    Description:
        Types and expected signs are given by name, so they cannot be misaligned with the data
        columns. Sign 1 means the default rate rises when the MEV rises, -1 means it falls, and 0
        lets the data decide. The group is the base MEV name and is kept for every transformed
        form, so that one model never holds two forms of the same MEV.

    Args:
        mev_type (dict) : MEV name to type ("Flow", "Rate", "Index" or "Price").
        mev_sign (dict) : MEV name to expected sign (1, -1 or 0).

    Returns:
        pd.DataFrame: One row per MEV with columns "mev", "type", "sign" and "group".
    """

    if set(mev_type) != set(mev_sign):
        raise ValueError("MEV names of the type and sign dictionaries do not match")

    names = list(mev_type)
    return pd.DataFrame({
        "mev": names,
        "type": [mev_type[name] for name in names],
        "sign": [mev_sign[name] for name in names],
        "group": names
    })


def mev_transformation(
    raw_data: pd.DataFrame,
    mev_config: pd.DataFrame
) -> dict:

    """
    Transform monthly MEVs into candidate regressors.

    Description:
        MEVs are time series that may not relate linearly to the dependent variable, so several
        forms are created. The data are first interpolated linearly to a monthly basis.
            1. First transformation
                - Year-on-year change: simple difference for Rate variables and percent change
                  for the others.
                - Natural logarithm: infinite values are set to zero.
                - Moving average over 3, 6, 9 and 12 months.
            2. Second transformation
                - Lags of 3, 6, 9 and 12 months of every series, so that leading indicators can
                  be captured.
        The type, expected sign and group are carried over to every transformed column in the
        same order as the data columns.

    Args:
        raw_data (pd.DataFrame)   : Monthly MEVs indexed by month-end date.
        mev_config (pd.DataFrame) : Output of build_mev_config.

    Returns:
        dict: {
            "data"   : pd.DataFrame — transformed MEVs, one column per candidate regressor,
            "config" : pd.DataFrame — type, expected sign and group per column of "data"
        }
    """

    main_cols = raw_data.columns
    data = raw_data.interpolate(method = "linear", axis = 0)
    rate_vars = mev_config.loc[mev_config["type"] == "Rate", "mev"].tolist()

    # First transformation
    diff = data[[c for c in main_cols if c in rate_vars]].diff(12).add_suffix("_C")
    pct = data[[c for c in main_cols if c not in rate_vars]].pct_change(12, fill_method = None).add_suffix("_C")
    log = np.log(data).replace([np.inf, -np.inf], 0).add_suffix("_LN")
    ma = pd.concat(
        [data[main_cols].rolling(w).mean().add_suffix(f"_MA{w}M") for w in (3, 6, 9, 12)],
        axis = 1
    )
    data = pd.concat([data, diff, pct, log, ma], axis = 1)

    # Second transformation
    lag = pd.concat([data.shift(l).add_suffix(f"_LAG{l}M") for l in (3, 6, 9, 12)], axis = 1)
    data = pd.concat([data, lag], axis = 1)

    # Map every column to its base MEV
    def base_name(col: str) -> str:
        col = col.rsplit("_LAG", 1)[0]
        return col.split("_")[0]

    config = _expand_config(data.columns, base_name, mev_config)
    return {"data": data, "config": config}


def prepare_cf_training_set(
    X: pd.DataFrame,
    y: pd.Series,
    start: str,
    end: str
) -> dict:

    """
    Prepare the dependent variable and the regressors for the CF model.

    Description:
        The default rate is converted to the cycle factor CF = Phi^-1(DR) and both CF and the
        MEVs are standardized, CF' = (CF - mean) / std, over the modelling window. With
        standardized data the regression intercept is zero. Regressors with missing values in
        the window or with zero variance are dropped. The means and standard deviations are
        kept to convert predictions back to default rates.

    Args:
        X (pd.DataFrame) : Transformed MEVs indexed by month-end date.
        y (pd.Series)    : Default rate in decimals indexed by month-end date.
        start (str)      : First date of the modelling window, e.g. "2013-03-31".
        end (str)        : Last date of the modelling window, e.g. "2019-12-31".

    Returns:
        dict: {
            "X"          : pd.DataFrame — standardized MEVs on the dates of y,
            "y"          : pd.Series    — standardized CF,
            "dr"         : pd.Series    — default rate in the window,
            "cf"         : pd.Series    — CF before standardization,
            "std_params" : pd.DataFrame — mean and std per MEV and for the dependent variable
        }
    """

    dr = y.loc[start:end]
    cf = pd.Series(norm.ppf(dr), index = dr.index, name = "cf")
    X_window = X.reindex(dr.index)

    # Keep regressors that are complete and vary in the window
    keep = X_window.notna().all() & (X_window.std() > 0)
    X_window = X_window.loc[:, keep]

    mean_x = X_window.mean()
    std_x = X_window.std()
    std_params = pd.DataFrame({"mean": mean_x, "std": std_x})
    std_params.loc["dependent_variable"] = [cf.mean(), cf.std()]
    std_params.index.name = "variable"

    return {
        "X": (X_window - mean_x) / std_x,
        "y": ((cf - cf.mean()) / cf.std()).rename("cf_std"),
        "dr": dr,
        "cf": cf,
        "std_params": std_params
    }


def single_regression(
    X: pd.DataFrame,
    y: pd.Series,
    mev_config: pd.DataFrame,
    p_threshold: float = 0.05,
    r2_threshold: float = 0.5
) -> pd.DataFrame:

    """
    Univariate analysis by single linear regression of every MEV.

    Description:
        Shortlists MEVs before the multivariate analysis. A variable passes when
            1. its p-value is below p_threshold,
            2. its R-Square is at least r2_threshold, and
            3. its coefficient follows the expected sign, or the expected sign is 0.
        The expected sign is matched to each column by name.

    Args:
        X (pd.DataFrame)          : Standardized MEVs.
        y (pd.Series)             : Standardized CF.
        mev_config (pd.DataFrame) : Type, expected sign and group per transformed MEV.
        p_threshold (float)       : p-value threshold (Default: 0.05).
        r2_threshold (float)      : R-Square threshold (Default: 0.5).

    Returns:
        pd.DataFrame: One row per MEV with columns "mev", "coefficient", "p_value", "r2", "sign",
        "sig_ok", "r2_ok", "sign_ok", "pass" and "category".
    """

    x_arr = X.to_numpy()
    y_arr = y.to_numpy()
    n = len(y_arr)

    # Vectorised correlation, p-value and slope
    corr = np.corrcoef(x_arr.T, y_arr)[-1, :-1]
    r2 = corr ** 2
    t_stat = corr * np.sqrt((n - 2) / (1 - r2 + 1e-12))
    p_values = 2 * t.sf(np.abs(t_stat), df = n - 2)
    coef = corr * (y_arr.std() / (x_arr.std(axis = 0) + 1e-12))

    # Expected sign matched by name
    sign = X.columns.map(mev_config.set_index("mev")["sign"]).to_numpy(dtype = float)

    results = pd.DataFrame({
        "mev": X.columns,
        "coefficient": coef,
        "p_value": p_values,
        "r2": r2,
        "sign": sign
    })
    results["sig_ok"] = results["p_value"] < p_threshold
    results["r2_ok"] = results["r2"] >= r2_threshold
    results["sign_ok"] = (results["sign"] == 0) | (np.sign(results["coefficient"]) == results["sign"])
    results["pass"] = results["sig_ok"] & results["r2_ok"] & results["sign_ok"]
    results["category"] = np.select(
        [~results["sig_ok"], ~results["r2_ok"], ~results["sign_ok"]],
        ["Not significant", "Low R-Square", "Wrong sign"],
        default = "Pass all 3"
    )
    return results


def multivariate_selection(
    X: pd.DataFrame,
    univariate_result: pd.DataFrame,
    mev_config: pd.DataFrame,
    n_select: int = 2
) -> dict:

    """
    Multivariate analysis by variable clustering.

    Description:
        Variable clustering splits the variables passed from the univariate analysis into
        non-overlapping clusters, so that variables are highly correlated within a cluster and
        weakly correlated across clusters. A cluster is split further while its second
        eigenvalue is above 1. In each cluster the variables kept are
            1. the n_select variables with the lowest R-Square ratio, and
            2. the n_select variables with the highest univariate R-Square.

    Args:
        X (pd.DataFrame)                 : Standardized MEVs.
        univariate_result (pd.DataFrame) : Output of single_regression.
        mev_config (pd.DataFrame)        : Type, expected sign and group per transformed MEV.
        n_select (int)                   : Number of variables per rule and cluster (Default: 2).

    Returns:
        dict: {
            "selected" : list         — [variable, group, cluster] per selected variable,
            "cluster"  : pd.DataFrame — clustering output with ranks and the "pass" flag
        }
    """

    passed_vars = univariate_result.loc[univariate_result["pass"], "mev"].tolist()

    cluster_opt = VarClusHi_Opt(X[passed_vars], maxeigval2 = 1, maxclus = None)
    cluster_opt.varclus()
    cluster_df = cluster_opt.rsquare.copy()
    cluster_df["Cluster"] += 1  # Cluster numbers start from 1

    cluster_df["r2"] = cluster_df["Variable"].map(univariate_result.set_index("mev")["r2"])
    cluster_df["group"] = cluster_df["Variable"].map(mev_config.set_index("mev")["group"])

    grouped = cluster_df.groupby("Cluster", sort = False)
    cluster_df["r2_ratio_rank"] = grouped["RS_Ratio"].rank(method = "first", ascending = True)
    cluster_df["r2_rank"] = grouped["r2"].rank(method = "first", ascending = False)
    cluster_df["pass"] = (cluster_df["r2_ratio_rank"] <= n_select) | (cluster_df["r2_rank"] <= n_select)

    selected = cluster_df.loc[cluster_df["pass"], ["Variable", "group", "Cluster"]].values.tolist()
    return {"selected": selected, "cluster": cluster_df}


def get_combinations(
    selected: list,
    max_vars: int = 3
) -> dict:

    """
    Build all admissible variable combinations.

    Description:
        Every combination of 1 to max_vars variables is generated under two constraints that
        limit multicollinearity: no two variables from the same cluster and no two forms of the
        same base MEV. The cap of max_vars keeps the models parsimonious.

    Args:
        selected (list) : [variable, group, cluster] per variable from multivariate_selection.
        max_vars (int)  : Maximum number of variables per model (Default: 3).

    Returns:
        dict: {
            "combinations"  : list — all admissible combinations, each a list of variable names,
            "count_by_size" : dict — number of combinations per number of variables
        }
    """

    # Encode cluster and group as bit flags
    cluster_id = {}
    group_id = {}
    encoded = []
    for name, group, cluster in selected:
        cluster_id.setdefault(cluster, len(cluster_id))
        group_id.setdefault(group, len(group_id))
        encoded.append((name, 1 << cluster_id[cluster], 1 << group_id[group]))

    n_data = len(encoded)
    combinations = []
    count_by_size = {}

    def dfs(
        idx: int,
        k: int,
        comb: list,
        used_clusters: int,
        used_groups: int,
        out: list
    ) -> None:

        """
        Depth-first search over the encoded variables.

        Description:
            Adds a variable only if its cluster and its group are not used yet.

        Args:
            idx (int)           : Position of the next candidate variable.
            k (int)             : Number of variables still to pick.
            comb (list)         : Current partial combination.
            used_clusters (int) : Bit flags of clusters already used.
            used_groups (int)   : Bit flags of groups already used.
            out (list)          : Collector of complete combinations.

        Returns:
            None: Complete combinations are appended to out.
        """

        if k == 0:
            out.append(comb.copy())
            return
        if n_data - idx < k:
            return

        name, cbit, gbit = encoded[idx]
        dfs(idx + 1, k, comb, used_clusters, used_groups, out)
        if not (used_clusters & cbit or used_groups & gbit):
            comb.append(name)
            dfs(idx + 1, k - 1, comb, used_clusters | cbit, used_groups | gbit, out)
            comb.pop()

    for size in range(1, max_vars + 1):
        found = []
        dfs(0, size, [], 0, 0, found)
        count_by_size[size] = len(found)
        combinations.extend(found)

    return {"combinations": combinations, "count_by_size": count_by_size}


def run_fwl_model(
    i: int,
    combination: list,
    X: pd.DataFrame,
    y: pd.Series,
    mev_config: pd.DataFrame,
    std_params: pd.DataFrame,
    threshold: dict
) -> dict:

    """
    Fit and test one multiple linear regression of the CF model.

    Description:
        Fits OLS of the standardized CF on the standardized MEVs of the combination. Because the
        data are standardized the intercept is zero, so its coefficient and p-value are set to
        zero. Models failing a hard criterion are rejected early: coefficient p-values (OLS and
        HAC), adjusted R-Square, residual normality, residual stationarity and VIF. The HAC
        (Newey-West) covariance allows models whose residuals are heteroscedastic or
        autocorrelated. Passing models are back-tested in sample (Exceed rate) and out of sample
        (Breach rate).

    Args:
        i (int)                   : Iteration number used to name the model.
        combination (list)        : Variable names of the model.
        X (pd.DataFrame)          : Standardized MEVs.
        y (pd.Series)             : Standardized CF.
        mev_config (pd.DataFrame) : Type, expected sign and group per transformed MEV.
        std_params (pd.DataFrame) : Output "std_params" of prepare_cf_training_set.
        threshold (dict)          : Pre-set thresholds of the model tests.

    Returns:
        dict: {
            "name"    : str             — model name, None when the model is rejected,
            "model"   : RegressionResults — fitted OLS model, None when rejected,
            "summary" : pd.DataFrame    — one row per coefficient with all test results, None when rejected
        }
    """

    rejected = {"name": None, "model": None, "summary": None}
    X_comb = sm.add_constant(X[combination], has_constant = "add")
    model = sm.OLS(y, X_comb).fit()

    p_values = np.array(model.pvalues)
    p_values[0] = 0.0  # Intercept is zero by standardization
    if np.any(p_values > threshold["p_value"]):
        return rejected
    if model.rsquared_adj < threshold["adj_r2"]:
        return rejected
    if ad_test(model.resid) <= threshold["normality"]:
        return rejected
    if coint_test(model.resid, len(combination)) > threshold["stationary"]:
        return rejected
    vif = np.array(vif_test(model.model.exog))
    if np.any(vif >= threshold["vif"]):
        return rejected

    # HAC (Newey-West) p-values
    lags = int(4 * (X_comb.shape[0] / 100) ** (2 / 9))
    hac_p_values = np.array(model.get_robustcov_results(cov_type = "HAC", maxlags = lags).pvalues)
    hac_p_values[0] = 0.0
    if np.any(hac_p_values > threshold["p_value"]):
        return rejected

    mean_cf = std_params.loc["dependent_variable", "mean"]
    std_cf = std_params.loc["dependent_variable", "std"]
    coefficients = np.array(model.params)
    coefficients[0] = 0.0

    name = f"MODEL_{i + 1}"
    summary = pd.DataFrame({
        "model_name": name,
        "model_member": np.arange(1, len(coefficients) + 1),
        "variable": model.params.index,
        "coefficient": coefficients,
        "ols_p_value": p_values,
        "hac_p_value": hac_p_values,
        "vif": vif,
        "r2": model.rsquared,
        "adj_r2": model.rsquared_adj,
        "normality": ad_test(model.resid),
        "heteroscedasticity": spec_white(model.resid, model.model.exog)[1],
        "autocorrelation": durbin_watson(model.resid),
        "stationary": coint_test(model.resid, len(combination)),
        "exceed_rate": back_testing(X_comb, y, model, mean_cf, std_cf),
        "breach_rate": out_sample_test(X_comb, y, mean_cf, std_cf)
    })
    summary["sign"] = summary["variable"].map(mev_config.set_index("mev")["sign"]).fillna(0)

    return {"name": name, "model": model, "summary": summary}


def run_all_fwl_models(
    combinations: list,
    X: pd.DataFrame,
    y: pd.Series,
    mev_config: pd.DataFrame,
    std_params: pd.DataFrame,
    threshold: dict,
    n_jobs: int = -1
) -> dict:

    """
    Fit every combination in parallel and keep the models that pass the hard criteria.

    Description:
        Runs run_fwl_model for each combination with joblib and collects the surviving models
        and their summaries.

    Args:
        combinations (list)       : Output "combinations" of get_combinations.
        X (pd.DataFrame)          : Standardized MEVs.
        y (pd.Series)             : Standardized CF.
        mev_config (pd.DataFrame) : Type, expected sign and group per transformed MEV.
        std_params (pd.DataFrame) : Output "std_params" of prepare_cf_training_set.
        threshold (dict)          : Pre-set thresholds of the model tests.
        n_jobs (int)              : Number of parallel jobs (Default: -1, all cores).

    Returns:
        dict: {
            "models"  : dict         — model name to fitted OLS model,
            "summary" : pd.DataFrame — summaries of all surviving models
        }
    """

    results = Parallel(n_jobs = n_jobs)(
        delayed(run_fwl_model)(i, combination, X, y, mev_config, std_params, threshold)
        for i, combination in enumerate(combinations)
    )
    results = [result for result in results if result["name"] is not None]

    return {
        "models": {result["name"]: result["model"] for result in results},
        "summary": pd.concat([result["summary"] for result in results], ignore_index = True)
    }


def _mask_selection(
    summary: pd.DataFrame,
    p_col: str,
    threshold: dict
) -> pd.Series:

    """
    Flag coefficients that pass the common linear-regression criteria.

    Description:
        Checks p-value, VIF, R-Square, adjusted R-Square, residual normality, residual
        stationarity, exceed rate, breach rate and the expected sign of each coefficient.

    Args:
        summary (pd.DataFrame) : Output "summary" of run_all_fwl_models.
        p_col (str)            : p-value column, "ols_p_value" or "hac_p_value".
        threshold (dict)       : Pre-set thresholds of the model tests.

    Returns:
        pd.Series: Boolean flag per row.
    """

    sign_ok = (summary["sign"] == 0) | (np.sign(summary["coefficient"]) == summary["sign"])

    return (
        (summary[p_col] < threshold["p_value"]) &
        (summary["vif"] < threshold["vif"]) &
        (summary["r2"] >= threshold["r2"]) &
        (summary["adj_r2"] >= threshold["adj_r2"]) &
        (summary["normality"] > threshold["normality"]) &
        (summary["stationary"] <= threshold["stationary"]) &
        (summary["exceed_rate"] <= threshold["exceed_rate"]) &
        (summary["breach_rate"] <= threshold["breach_rate"]) &
        sign_ok
    )


def select_candidate_models(
    summary: pd.DataFrame,
    models: dict,
    threshold: dict
) -> dict:

    """
    Select the candidate models that pass every criterion.

    Description:
        A model is a candidate when all its coefficients pass the common criteria and either
            1. the OLS p-values pass and the residuals are homoscedastic (White test) and not
               autocorrelated (Durbin-Watson inside the range), or
            2. the HAC p-values pass, which allows heteroscedastic or autocorrelated residuals.
        Candidates are sorted by adjusted R-Square from high to low.

    Args:
        summary (pd.DataFrame) : Output "summary" of run_all_fwl_models.
        models (dict)          : Output "models" of run_all_fwl_models.
        threshold (dict)       : Pre-set thresholds of the model tests.

    Returns:
        dict: {
            "summary" : pd.DataFrame — summary rows of the candidate models,
            "models"  : dict         — candidate model name to fitted OLS model
        }
    """

    low, high = threshold["autocorrelation"]
    ols_mask = (
        _mask_selection(summary, "ols_p_value", threshold) &
        (summary["heteroscedasticity"] > threshold["heteroscedasticity"]) &
        summary["autocorrelation"].between(low, high, inclusive = "both")
    )
    hac_mask = _mask_selection(summary, "hac_p_value", threshold)

    # A model passes only if every one of its rows passes
    ols_pass = ols_mask.groupby(summary["model_name"]).transform("all")
    hac_pass = hac_mask.groupby(summary["model_name"]).transform("all")

    candidates = (
        summary[ols_pass | hac_pass]
        .sort_values(["adj_r2", "model_name", "model_member"], ascending = [False, True, True])
        .reset_index(drop = True)
    )
    return {
        "summary": candidates,
        "models": {name: models[name] for name in candidates["model_name"].unique()}
    }


def predict_default_rate(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    X: pd.DataFrame,
    std_params: pd.DataFrame
) -> pd.Series:

    """
    Predict the default rate from a fitted CF model.

    Description:
        Builds the design matrix from the model variables, predicts the standardized CF with a
        zero intercept and converts it back with PD = Phi(CF' * std + mean).

    Args:
        model (sm.regression.linear_model.RegressionResultsWrapper) : Fitted OLS model.
        X (pd.DataFrame)          : Standardized MEVs.
        std_params (pd.DataFrame) : Output "std_params" of prepare_cf_training_set.

    Returns:
        pd.Series: Predicted default rate in decimals.
    """

    variables = [v for v in model.params.index if v != "const"]
    cf_std = X[variables].to_numpy() @ model.params[variables].to_numpy()
    mean_cf = std_params.loc["dependent_variable", "mean"]
    std_cf = std_params.loc["dependent_variable", "std"]
    return pd.Series(norm.cdf(cf_std * std_cf + mean_cf), index = X.index, name = "predicted_dr")

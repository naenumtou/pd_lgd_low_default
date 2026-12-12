import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller


def vif_test(
    x: np.ndarray
) -> list:

    """
    Compute the Variance Inflation Factor (VIF) of each independent variable.

    Description:
        Multicollinearity arises when two or more predictors in a multiple regression are highly
        correlated, so one can be linearly predicted from the others. The VIF measures how much
        the variance of an estimated coefficient is inflated compared with uncorrelated
        predictors. The first column is the intercept and receives 0. A model with a single
        variable has VIF equal to 1 by definition.

    Args:
        x (np.ndarray) : Design matrix with the intercept in the first column.

    Returns:
        list: VIF per column, the intercept first.
    """

    if x.shape[1] == 2:
        return [0.0, 1.0]

    vif = [variance_inflation_factor(x, i) for i in range(x.shape[1])]
    vif[0] = 0.0  # Intercept does not need VIF
    return vif


def ad_test(
    residual: pd.Series
) -> float:

    """
    Anderson-Darling test for residual normality.

    Description:
        Tests the null hypothesis that the residuals follow a normal distribution with mean and
        variance estimated from the sample. A p-value above the threshold means the residuals
        are consistent with normality.

    Args:
        residual (pd.Series) : Model residuals.

    Returns:
        float: p-value of the test.
    """

    _, p_value = normal_ad(np.asarray(residual))
    return float(p_value)


def coint_test(
    residual: pd.Series,
    n_vars: int
) -> float:

    """
    Engle-Granger cointegration test for residual stationarity.

    Description:
        The MEVs may be non-stationary on their own, but the regression is acceptable when its
        residuals are stationary, meaning the variables are cointegrated. The ADF statistic is
        computed on the residuals of the OLS fit with intercept, using no constant and no trend
        and the lag length chosen by AIC. The residuals come from an OLS fit that minimises their
        variance, so the standard Dickey-Fuller p-value overstates stationarity. The p-value is
        taken from the MacKinnon (2010) cointegration response surface with N = n_vars + 1
        variables, which is equivalent to statsmodels coint(y, X, trend = "c"). A p-value at or
        below the threshold means the residuals are stationary.

    Args:
        residual (pd.Series) : Model residuals (OLS with intercept).
        n_vars (int)         : Number of MEVs in the model (Excluding intercept).

    Returns:
        float: p-value of the test.
    """

    adf_stat = adfuller(residual, maxlag = None, regression = "n", autolag = "AIC", result_object = False)[0]
    p_value = mackinnonp(adf_stat, regression = "c", N = n_vars + 1)
    return float(p_value)


def cf_to_probability(
    cf_standardized: np.ndarray,
    mean_cf: float,
    std_cf: float
) -> np.ndarray:

    """
    Convert a standardized cycle factor back to a probability.

    Description:
        Reverses the standardization CF' = (CF - mean) / std and then applies the standard normal
        CDF, so that PD = Phi(CF' * std + mean).

    Args:
        cf_standardized (np.ndarray) : Standardized cycle factor CF'.
        mean_cf (float)              : Mean of CF used for the standardization.
        std_cf (float)               : Standard deviation of CF used for the standardization.

    Returns:
        np.ndarray: Probability in decimals.
    """

    return norm.cdf(np.asarray(cf_standardized) * std_cf + mean_cf)


def back_testing(
    X: pd.DataFrame,
    y: pd.Series,
    model: sm.regression.linear_model.RegressionResultsWrapper,
    mean_cf: float,
    std_cf: float
) -> float:

    """
    In-sample back-testing (Exceed rate).

    Description:
        Converts the actual and the predicted standardized CF back to probabilities and builds a
        band of the prediction plus and minus 2 standard deviations of the predicted series. The
        band reflects how much the model prediction moves over the cycle when the model is used.
        The exceed rate is the share of actual observations outside the band.

    Args:
        X (pd.DataFrame)  : Design matrix with the intercept, as used to fit the model.
        y (pd.Series)     : Standardized CF used to fit the model.
        model (sm.regression.linear_model.RegressionResultsWrapper) : Fitted OLS model.
        mean_cf (float)   : Mean of CF used for the standardization.
        std_cf (float)    : Standard deviation of CF used for the standardization.

    Returns:
        float: Exceed rate.
    """

    y_pred = pd.Series(cf_to_probability(model.predict(X), mean_cf, std_cf))
    y_true = pd.Series(cf_to_probability(y, mean_cf, std_cf))

    sd = y_pred.std()
    outside = y_true.lt(y_pred - 2 * sd) | y_true.gt(y_pred + 2 * sd)
    return float(outside.sum() / len(y_true))


def out_sample_test(
    X: pd.DataFrame,
    y: pd.Series,
    mean_cf: float,
    std_cf: float,
    test_size: int = 4
) -> float:

    """
    Out-of-sample back-testing with rolling windows (Breach rate).

    Description:
        The training window is fixed at half of the sample and rolls forward by one period.
        In each round the same variables are re-fitted on the training window and tested on
        the next test_size periods (4 quarters = 1 year). The band of the prediction plus and
        minus 2 standard deviations of the predicted series is built on the testing window.
        The breach rate is the number of actual observations outside the band divided by
        the number of observations tested over all rounds.

    Args:
        X (pd.DataFrame) : Design matrix with the intercept.
        y (pd.Series)    : Standardized CF.
        mean_cf (float)  : Mean of CF used for the standardization.
        std_cf (float)   : Standard deviation of CF used for the standardization.
        test_size (int)  : Number of periods tested in each round (Default: 4).

    Returns:
        float: Breach rate.
    """

    size = len(X)
    train_size = size // 2

    breach = 0
    tested = 0
    for i in range(train_size, size - test_size + 1):
        X_train, X_test = X.iloc[i - train_size:i], X.iloc[i:i + test_size]
        y_train, y_test = y.iloc[i - train_size:i], y.iloc[i:i + test_size]

        # Re-fit the same combination on the training window
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Short windows can be rank-deficient
            model = sm.OLS(y_train, X_train).fit()

        y_pred = pd.Series(cf_to_probability(model.predict(X_test), mean_cf, std_cf))
        y_true = pd.Series(cf_to_probability(y_test, mean_cf, std_cf))

        sd = y_pred.std()
        outside = y_true.lt(y_pred - 2 * sd) | y_true.gt(y_pred + 2 * sd)
        breach += int(outside.sum())
        tested += len(y_true)

    return float(breach / tested)

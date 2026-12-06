import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import to_rgb

from src.frye_jacobs_lgd import lgd_risk_index, conditional_lgd


def _text_color(
    rgba: tuple
) -> str:

    """
    Choose a readable annotation color for a heatmap cell.

    Description:
        Uses the relative luminance of the cell color. Light cells get dark text and dark
        cells get white text.

    Args:
        rgba (tuple) : Cell color as an RGBA tuple with values in [0, 1].

    Returns:
        str: "#1a1a1a" for light cells or "#ffffff" for dark cells.
    """

    red, green, blue = to_rgb(rgba)
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    return "#1a1a1a" if luminance > 0.5 else "#ffffff"


def plot_tpm_heatmap(
    tpm: np.ndarray,
    ratings: list,
    title: str,
    cmap: str = "RdYlGn_r",
    figsize: tuple = (8, 7)
) -> plt.Figure:

    """
    Plot a transition probability matrix as an annotated heatmap.

    Description:
        Shows each cell in percent with 2 decimals (e.g. 90.87%). The color scale is fixed
        from 0% (Green) to 100% (Red), so low probabilities including 0% are green and
        the same color means the same probability across every TPM in the notebook. No
        color bar is drawn because every cell is annotated.
        Rows are the rating at the start of the year and columns the rating at the end.

    Args:
        tpm (np.ndarray) : Transition probability matrix in decimals, shape (8, 8).
        ratings (list)   : Rating labels in order.
        title (str)      : Chart title.
        cmap (str)       : Matplotlib colormap from low to high (Default: "RdYlGn_r").
        figsize (tuple)  : Figure size in inches (Default: (8, 7)).

    Returns:
        plt.Figure: Heatmap figure.
    """

    values = tpm * 100.0
    fig, ax = plt.subplots(figsize = figsize)
    image = ax.imshow(values, cmap = cmap, vmin = 0.0, vmax = 100.0, aspect = "auto")

    # Annotate every cell in percent with 2 decimals
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(
                j,
                i,
                f"{values[i, j]:.2f}%",
                ha = "center",
                va = "center",
                fontsize = 9,
                color = _text_color(image.cmap(image.norm(values[i, j])))
            )

    # White gaps between cells and labelled axes
    ax.set_xticks(np.arange(len(ratings)), labels = ratings)
    ax.set_yticks(np.arange(len(ratings)), labels = ratings)
    ax.set_xticks(np.arange(len(ratings) + 1) - 0.5, minor = True)
    ax.set_yticks(np.arange(len(ratings) + 1) - 0.5, minor = True)
    ax.grid(which = "minor", color = "#ffffff", linewidth = 2)
    ax.tick_params(which = "both", length = 0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xlabel("Rating at end of year")
    ax.set_ylabel("Rating at start of year")
    ax.set_title(title, loc = "center", fontsize = 12)

    fig.tight_layout()

    # Close so the figure is displayed once when returned to the notebook
    plt.close(fig)
    return fig


def plot_dependent_variable(
    dr: pd.Series,
    cf_standardized: pd.Series,
    figsize: tuple = (10, 5)
) -> plt.Figure:

    """
    Plot the default rate against the standardized cycle factor.

    Description:
        Shows the default rate in percent on the right axis and the standardized CF used as the
        dependent variable on the left axis.

    Args:
        dr (pd.Series)              : Default rate in decimals.
        cf_standardized (pd.Series) : Standardized CF.
        figsize (tuple)             : Figure size in inches (Default: (10, 5)).

    Returns:
        plt.Figure: Line chart.
    """

    fig, ax = plt.subplots(figsize = figsize)
    ax.plot(cf_standardized.index, cf_standardized, color = "#1f77b4", linewidth = 2, label = "Standardized CF")
    ax.set_ylabel("Standardized CF")

    ax_right = ax.twinx()
    ax_right.plot(dr.index, dr * 100, color = "#7f7f7f", linewidth = 2, linestyle = "--", label = "NPL ratio")
    ax_right.yaxis.set_major_formatter(lambda value, _: f"{value:.2f}%")
    ax_right.set_ylabel("NPL ratio")

    lines, labels = ax.get_legend_handles_labels()
    lines_right, labels_right = ax_right.get_legend_handles_labels()
    ax.legend(lines + lines_right, labels + labels_right, loc = "upper right", frameon = False)
    ax.set_title("Dependent variable", loc = "center", fontsize = 12)
    ax.spines["top"].set_visible(False)
    ax_right.spines["top"].set_visible(False)

    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_univariate(
    result: pd.DataFrame,
    p_threshold: float = 0.05,
    r2_threshold: float = 0.5,
    figsize: tuple = (10, 6)
) -> plt.Figure:

    """
    Plot the univariate analysis result.

    Description:
        Scatter of R-Square against -log10(p-value) for every MEV, coloured by the first
        criterion it fails. Dashed lines mark the thresholds.

    Args:
        result (pd.DataFrame) : Output of single_regression.
        p_threshold (float)   : p-value threshold (Default: 0.05).
        r2_threshold (float)  : R-Square threshold (Default: 0.5).
        figsize (tuple)       : Figure size in inches (Default: (10, 6)).

    Returns:
        plt.Figure: Scatter chart.
    """

    palette = {
        "Not significant": "#bdbdbd",
        "Low R-Square": "#f39c12",
        "Wrong sign": "#e74c3c",
        "Pass all 3": "#2ecc71"
    }
    neg_log_p = -np.log10(result["p_value"].clip(lower = 1e-300))

    fig, ax = plt.subplots(figsize = figsize)
    for category, color in palette.items():
        mask = result["category"] == category
        ax.scatter(
            neg_log_p[mask],
            result.loc[mask, "r2"],
            s = 30 if category == "Pass all 3" else 16,
            color = color,
            alpha = 1.0 if category == "Pass all 3" else 0.6,
            label = f"{category} ({mask.sum()})"
        )

    ax.axvline(-np.log10(p_threshold), color = "#7f7f7f", linewidth = 1, linestyle = "--")
    ax.axhline(r2_threshold, color = "#7f7f7f", linewidth = 1, linestyle = "--")
    ax.set_xlabel("-log10(p-value)")
    ax.set_ylabel("R-Square")
    ax.set_title("Univariate analysis", loc = "center", fontsize = 12)
    ax.legend(loc = "lower right", frameon = False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_cluster_timeseries(
    X: pd.DataFrame,
    cluster: pd.DataFrame,
    n_cols: int = 3
) -> plt.Figure:

    """
    Plot the variables of each cluster as z-scores over time.

    Description:
        Every variable in a cluster is drawn in light gray and the selected variables are
        highlighted in colour with a legend.

    Args:
        X (pd.DataFrame)       : Standardized MEVs.
        cluster (pd.DataFrame) : Output "cluster" of multivariate_selection.
        n_cols (int)           : Number of panels per row (Default: 3).

    Returns:
        plt.Figure: Small multiples, one panel per cluster.
    """

    clusters = sorted(cluster["Cluster"].unique())
    n_rows = int(np.ceil(len(clusters) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize = (6 * n_cols, 3.2 * n_rows), sharex = True, sharey = True)
    axs = np.atleast_1d(axs).ravel()

    for ax, number in zip(axs, clusters):
        members = cluster.loc[cluster["Cluster"] == number, "Variable"].tolist()
        selected = cluster.loc[(cluster["Cluster"] == number) & cluster["pass"], "Variable"].tolist()
        ax.plot(X.index, X[members], color = "#bdbdbd", linewidth = 0.6)
        for variable in selected:
            ax.plot(X.index, X[variable], linewidth = 2, label = variable)
        ax.set_title(f"Cluster {number}", loc = "center", fontsize = 11)
        ax.legend(loc = "upper left", fontsize = 7, frameon = False)
        ax.spines[["top", "right"]].set_visible(False)

    # Hide unused panels
    for ax in axs[len(clusters):]:
        ax.set_visible(False)

    fig.supylabel("Z-score")
    fig.suptitle("Multivariate analysis (Variable clustering)", fontsize = 12)
    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_backtest(
    dr: pd.Series,
    predicted_dr: pd.Series,
    model_name: str,
    adj_r2: float,
    figsize: tuple = (10, 5)
) -> plt.Figure:

    """
    Plot the actual default rate against the model prediction.

    Description:
        Shows the actual and the predicted default rate in percent with a band of the prediction
        plus and minus 2 standard deviations of the predicted series.

    Args:
        dr (pd.Series)           : Actual default rate in decimals.
        predicted_dr (pd.Series) : Predicted default rate in decimals.
        model_name (str)         : Model name for the title.
        adj_r2 (float)           : Adjusted R-Square shown in the legend.
        figsize (tuple)          : Figure size in inches (Default: (10, 5)).

    Returns:
        plt.Figure: Line chart.
    """

    sd = predicted_dr.std()
    fig, ax = plt.subplots(figsize = figsize)
    ax.fill_between(
        predicted_dr.index,
        (predicted_dr - 2 * sd) * 100,
        (predicted_dr + 2 * sd) * 100,
        color = "#7f7f7f",
        alpha = 0.15,
        label = "Prediction +/- 2 S.D."
    )
    ax.plot(dr.index, dr * 100, color = "#1f77b4", linewidth = 2, label = "Actual")
    ax.plot(predicted_dr.index, predicted_dr * 100, color = "#d62728", linewidth = 2, linestyle = "--", label = "Predicted")
    ax.plot([], [], " ", label = f"Adj. R-Square: {adj_r2 * 100:.2f}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.2f}%")
    ax.set_title(f"Back-testing: {model_name}", loc = "center", fontsize = 12)
    ax.legend(loc = "upper right", frameon = False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    plt.close(fig)
    return fig


def plot_lifetime_pd(
    pit: pd.DataFrame,
    ttc: pd.DataFrame,
    n_cols: int = 4
) -> plt.Figure:

    """
    Plot the cumulative lifetime PD of each rating, PiT against TTC.

    Description:
        One panel per starting rating with the PiT curve as a solid line and the TTC curve as
        a dashed gray line. Each panel has its own y-axis because PDs differ by orders of
        magnitude across ratings.

    Args:
        pit (pd.DataFrame) : Cumulative PiT PD, one row per rating and one column per year.
        ttc (pd.DataFrame) : Cumulative TTC PD with the same shape.
        n_cols (int)       : Number of panels per row (Default: 4).

    Returns:
        plt.Figure: Small multiples, one panel per rating.
    """

    ratings = list(pit.index)
    n_rows = int(np.ceil(len(ratings) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize = (4.5 * n_cols, 3.4 * n_rows), sharex = True, squeeze = False)
    axs = axs.ravel()
    years = pit.columns.to_numpy()

    for ax, rating in zip(axs, ratings):
        ax.plot(years, ttc.loc[rating] * 100, color = "#7f7f7f", linewidth = 2, linestyle = "--", label = "TTC")
        ax.plot(years, pit.loc[rating] * 100, color = "#1f77b4", linewidth = 2, label = "PiT")
        ax.set_title(rating, loc = "center", fontsize = 11)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.2f}%")
        ax.spines[["top", "right"]].set_visible(False)

    # Hide unused panels
    for ax in axs[len(ratings):]:
        ax.set_visible(False)

    axs[0].legend(loc = "upper left", frameon = False)
    fig.supxlabel("Year")
    fig.supylabel("Cumulative PD")
    fig.suptitle("Lifetime PD term structure", fontsize = 12)
    fig.tight_layout(rect = (0.02, 0, 1, 1))  # Leave room for the shared y-axis label
    plt.close(fig)
    return fig


def plot_lgd_function(
    pd_ttc: float,
    rho: float,
    elgd: dict,
    rating: str,
    cdr_points: dict = None,
    max_cdr: float = 0.3,
    figsize: tuple = (10, 6)
) -> plt.Figure:

    """
    Plot the LGD function of one rating for each seniority.

    Description:
        Draws cLGD against cDR for every seniority. Optional markers show the conditional
        default rates of the forecast years and the TTC PD.

    Args:
        pd_ttc (float)     : TTC one-year default probability of the rating.
        rho (float)        : Asset correlation of the rating.
        elgd (dict)        : Seniority to expected LGD in decimals.
        rating (str)       : Rating label for the title.
        cdr_points (dict)  : Label to conditional default rate to mark on each curve (Default: None).
        max_cdr (float)    : Upper end of the default-rate axis (Default: 0.3).
        figsize (tuple)    : Figure size in inches (Default: (10, 6)).

    Returns:
        plt.Figure: Line chart.
    """

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    markers = ["o", "s", "D", "^"]
    grid = np.linspace(1e-4, max_cdr, 300)

    fig, ax = plt.subplots(figsize = figsize)
    for color, (seniority, value) in zip(palette, elgd.items()):
        k = lgd_risk_index(np.array([pd_ttc]), value, np.array([rho]))[0]
        ax.plot(grid * 100, conditional_lgd(grid, k) * 100, color = color, linewidth = 2, label = f"{seniority} (ELGD {value * 100:.2f}%)")
        if cdr_points:
            for marker, (label, cdr) in zip(markers, cdr_points.items()):
                ax.scatter(cdr * 100, conditional_lgd(np.array([cdr]), k)[0] * 100, color = color, marker = marker, s = 40, zorder = 3)

    # Marker legend for the default-rate points
    if cdr_points:
        for marker, label in zip(markers, cdr_points):
            ax.scatter([], [], color = "#7f7f7f", marker = marker, s = 40, label = label)

    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_xlabel("Conditionally expected default rate (cDR)")
    ax.set_ylabel("Conditionally expected LGD (cLGD)")
    ax.set_title(f"LGD function - {rating}", loc = "center", fontsize = 12)
    ax.legend(loc = "lower right", frameon = False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    plt.close(fig)
    return fig

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb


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
    figsize: tuple = (9, 7)
) -> plt.Figure:

    """
    Plot a transition probability matrix as an annotated heatmap.

    Description:
        Shows each cell in percent with 2 decimals (e.g. 90.87%). The color scale is fixed
        from 0% (Green) to 100% (Red), so low probabilities including 0% are green and
        the same color means the same probability across every TPM in the notebook.
        Rows are the rating at the start of the year and columns the rating at the end.

    Args:
        tpm (np.ndarray) : Transition probability matrix in decimals, shape (8, 8).
        ratings (list)   : Rating labels in order.
        title (str)      : Chart title.
        cmap (str)       : Matplotlib colormap from low to high (Default: "RdYlGn_r").
        figsize (tuple)  : Figure size in inches (Default: (9, 7)).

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
    ax.set_title(title, loc = "left", fontsize = 12)

    colorbar = fig.colorbar(image, ax = ax, fraction = 0.04, pad = 0.02)
    colorbar.ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    colorbar.outline.set_visible(False)

    fig.tight_layout()

    # Close so the figure is displayed once when returned to the notebook
    plt.close(fig)
    return fig

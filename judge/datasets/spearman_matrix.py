import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from matplotlib.colors import LinearSegmentedColormap


def compute_spearman_matrices(df: pd.DataFrame, num_people: int = 6):
    """
    Compute Spearman correlation matrices between different individuals on 'what' and 'why' dimensions.

    Parameters:
    df (pd.DataFrame): DataFrame containing columns 'human_what@V1', 'human_why@V1', ... 'human_what@Vnum_people', 'human_why@Vnum_people'

    Returns:
    tuple: (what_matrix, why_matrix)
        - what_matrix: numpy array where element [i,j] represents Spearman correlation between volunteer i and j on 'what'
        - why_matrix: numpy array where element [i,j] represents Spearman correlation between volunteer i and j on 'why'
    """
    what_matrix = np.zeros((num_people, num_people))
    why_matrix = np.zeros((num_people, num_people))

    what_ratings = {}
    why_ratings = {}
    for i in range(1, num_people + 1):
        what_col = f"human_what@V{i}"
        why_col = f"human_why@V{i}"

        if what_col in df.columns and why_col in df.columns:
            what_ratings[i] = df[what_col].to_list()
            why_ratings[i] = df[why_col].to_list()
        else:
            raise ValueError(f"Columns {what_col} and/or {why_col} not found in the DataFrame")

    for i in range(1, num_people + 1):
        for j in range(1, num_people + 1):
            if i == j:
                what_matrix[i - 1, j - 1] = 1.0
                why_matrix[i - 1, j - 1] = 1.0
            else:
                what_corr, _ = spearmanr(what_ratings[i], what_ratings[j])
                what_matrix[i - 1, j - 1] = what_corr

                why_corr, _ = spearmanr(why_ratings[i], why_ratings[j])
                why_matrix[i - 1, j - 1] = why_corr

    return what_matrix, why_matrix


def plot_combined_correlation_matrix(what_matrix: np.array, why_matrix: np.array, save_path: str):
    """Create and save a combined correlation heatmap visualization with 'what' correlations
    in the upper triangle and 'why' correlations in the lower triangle. The Figure 1 in the paper.
    """
    assert what_matrix.shape == why_matrix.shape, "Both matrices must have the same dimensions"
    assert len(what_matrix.shape) == 2, "Matrices must be 2-dimensional"
    assert what_matrix.shape[0] == what_matrix.shape[1], "Matrices must be square"

    n = what_matrix.shape[0]
    combined = np.zeros((n, n))
    mask_upper = np.triu_indices(n)
    mask_lower = np.tril_indices(n)

    combined[mask_upper] = what_matrix[mask_upper]
    combined[mask_lower] = why_matrix[mask_lower]

    plt.figure(figsize=(8, 8))
    colors_blue = plt.cm.Blues(np.linspace(0.3, 1, 256))
    colors_green = plt.cm.Greens(np.linspace(0.3, 1, 256))
    blue_cmap = LinearSegmentedColormap.from_list("Blues_custom", colors_blue)
    green_cmap = LinearSegmentedColormap.from_list("Greens_custom", colors_green)

    mask_upper_plot = np.zeros_like(combined, dtype=bool)
    mask_lower_plot = np.zeros_like(combined, dtype=bool)

    for i in range(n):
        for j in range(n):
            if i >= j:
                mask_upper_plot[i, j] = True

    for i in range(n):
        for j in range(n):
            if i <= j and i != j:
                mask_lower_plot[i, j] = True

    ax = sns.heatmap(
        combined,
        mask=mask_upper_plot,
        cmap=blue_cmap,
        vmin=0.5,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        linewidths=1,
        annot_kws={"size": 24, "weight": "bold", "color": "white"},
        cbar=False,
    )

    sns.heatmap(
        combined,
        mask=mask_lower_plot,
        cmap=green_cmap,
        vmin=0.5,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        linewidths=1,
        annot_kws={"size": 24, "weight": "bold", "color": "white"},
        cbar=False,
        ax=ax,
    )

    labels = [f"V{i + 1}" for i in range(n)]
    plt.xticks(np.arange(n) + 0.5, labels, rotation=0, fontsize=16)
    plt.yticks(np.arange(n) + 0.5, labels, rotation=0, fontsize=16)
    plt.tight_layout()
    plt.savefig(save_path, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    df = pd.read_csv("human_rattings.csv")
    what, why = compute_spearman_matrices(df, num_people=6)
    print("what", what, sep="\n")
    print("why", why, sep="\n")
    plot_combined_correlation_matrix(what, why, "volunteer_correlations.pdf")

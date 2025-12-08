import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

plt.rcParams.update(
    {
        "axes.titlesize": 16,
        "axes.labelsize": 16,
        "font.size": 12,
    }
)


def plot_infections_deaths(t, Y):
    """
    Create two side-by-side plots showing infections and mortality for pathogens A and B.

    Parameters:
    -----------
    t : array-like
        Array of timesteps
    Y : ndarray
        Matrix of simulated compartment values (one column for every timestep)
        Expected compartment order:
            SS, SI, SR, IR, SV, IV, RV, IS, RS, RI, VS, VI, VR, RR, VV, D_A, D_B
            0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,  16
    """
    # Extract all compartments with two-letter abbreviations
    SI = Y[1, :]  # Susceptible to B, Infected with A
    IS = Y[7, :]  # Infected with B, Susceptible to A
    SR = Y[2, :]  # Susceptible to B, Recovered from A
    IV = Y[5, :]  # Infected with A, Vaccinated for B
    RV = Y[6, :]  # Recovered from A, Vaccinated for B
    RS = Y[8, :]  # Recovered from B, Susceptible to A
    IR = Y[3, :]  # Infected with B, Recovered from A
    RI = Y[9, :]  # Recovered from B, Infected with A
    VI = Y[11, :]  # Vaccinated for A, Infected with B
    VR = Y[12, :]  # Vaccinated for A, Recovered from B
    RR = Y[13, :]  # Recovered from both
    DA = Y[15, :]  # Dead from A
    DB = Y[16, :]  # Dead from B

    # Calculate current infections
    current_infections_A = IS + IR + IV  # Infected with A
    current_infections_B = SI + RI + VI  # Infected with B
    total_current_infections = (
        current_infections_A + current_infections_B
    )  # Total currently infected

    # Calculate cumulative infections (ever infected = currently infected + recovered + dead)
    # For pathogen A: all compartments that have had A infection
    cumulative_infections_A = current_infections_A + RS + RI + RV + RR + DA
    # For pathogen B: all compartments that have had B infection
    cumulative_infections_B = current_infections_B + SR + IR + VR + RR + DB

    # Calculate current and cumulative deaths
    current_deaths_A = DA
    current_deaths_B = DB
    total_deaths = DA + DB

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # transform from time units to time steps
    x = np.arange(len(t))

    # Plot 1: Infections
    ax1.plot(x, current_infections_A, "r-", label="Current A", linewidth=2, alpha=0.7)
    ax1.plot(x, current_infections_B, "b-", label="Current B", linewidth=2, alpha=0.7)
    ax1.plot(
        x,
        total_current_infections,
        "k-",
        label="Total Current",
        linewidth=3,
        alpha=0.7,
        zorder=-1,
    )
    ax1.plot(x, cumulative_infections_A, "r--", label="Cumulative A", linewidth=2)
    ax1.plot(x, cumulative_infections_B, "b--", label="Cumulative B", linewidth=2)
    ax1.set_title("Infections")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Count")
    ax1.legend(frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Plot 2: Mortality
    ax2.plot(x, current_deaths_A, "r-", label="A", linewidth=2, alpha=0.7)
    ax2.plot(x, current_deaths_B, "b-", label="B", linewidth=2, alpha=0.7)
    ax2.plot(x, total_deaths, "k-", label="Total", linewidth=3, alpha=0.7, zorder=-1)
    ax2.set_title("Mortality")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Count")
    ax2.legend(frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    return fig, (ax1, ax2)


def plot_burden_heatmap(
    burden_matrix,
    x_tick_labels,
    y_tick_labels,
    annotate=True,
    annotation_color="yellow",
    norm_by="row",
    n_decimals_format=2,
):
    # normalize burdens to be multiplicative relative to no vax
    if norm_by == "row":
        norm_burden_matrix = burden_matrix / burden_matrix[0, :]
    elif norm_by == "corner":
        norm_burden_matrix = burden_matrix / burden_matrix[0, 0]

    ax = sns.heatmap(
        norm_burden_matrix,
        square=True,
        cmap=plt.cm.bwr,
        center=1.0,
        cbar_kws={
            "label": "Burden relative to no vaccination",
            "format": "%.1f",
        },
    )
    ax.set_xticks(
        ticks=np.arange(len(x_tick_labels)) + 0.5,
        labels=[f"{x:.{n_decimals_format}f}" for x in x_tick_labels],
        rotation=45,
        ha="center",
    )
    ax.set_yticks(
        ticks=np.arange(len(y_tick_labels)) + 0.5,
        labels=[f"{y:.{n_decimals_format}f}" for y in y_tick_labels],
        rotation=0,
    )
    ax.invert_yaxis()

    # Draw dashed contour line at burden = 1 (boundary between burden < 1 and burden > 1)
    # Exclude first row (which is all 1s) from contour calculation
    norm_burden_subset = norm_burden_matrix[1:, :]

    # Create coordinate grids at cell centers for proper alignment
    x = np.arange(norm_burden_subset.shape[1])
    y = np.arange(norm_burden_subset.shape[0])
    X, Y = np.meshgrid(x, y)

    # Draw contour at level 1.0
    # Place data at cell centers: row 1 at y=1.5, row 2 at y=2.5, etc.
    contour = ax.contour(
        X + 0.5,  # X at cell centers: 0.5, 1.5, 2.5, ...
        Y + 1.5,  # Y at cell centers: 1.5, 2.5, 3.5, ... (starting from row 1)
        norm_burden_subset,
        levels=[1.0],
        colors="black",
        linestyles="--",
        linewidths=2,
    )

    # Find a representative point on the contour for annotation placement
    # Use the middle y-position (accounting for offset)
    mid_y = (norm_burden_matrix.shape[0] + 1) / 2

    # Find approximate x position where contour crosses mid_y
    if len(contour.collections) > 0 and len(contour.collections[0].get_paths()) > 0:
        # Get the contour path
        path = contour.collections[0].get_paths()[0]
        vertices = path.vertices

        # Find point closest to mid_y
        if len(vertices) > 0:
            y_dists = np.abs(vertices[:, 1] - mid_y)
            closest_idx = np.argmin(y_dists)
            line_x = vertices[closest_idx, 0]
        else:
            # Fallback if no contour found
            line_x = norm_burden_matrix.shape[1] / 2
    else:
        # Fallback if no contour found
        line_x = norm_burden_matrix.shape[1] / 2

    if annotate:
        # Add arrow annotations on either side of the contour
        # Use yellow text for better contrast against red/blue colormap
        ax.annotate(
            "",
            xy=(line_x + 1.5, mid_y),
            xytext=(line_x, mid_y),
            arrowprops=dict(
                facecolor="k", edgecolor="black", arrowstyle="->", linewidth=1
            ),
        )
        ax.text(
            line_x + 1.5,
            mid_y,
            "Vax\nincreases\nburden",
            va="center",
            color=annotation_color,
        )
        ax.annotate(
            "",
            xy=(line_x - 1.5, mid_y),
            xytext=(line_x, mid_y),
            arrowprops=dict(
                facecolor="k", edgecolor="black", arrowstyle="->", linewidth=1
            ),
        )
        ax.text(
            line_x - 1.5,
            mid_y,
            "Vax\ndecreases\nburden",
            va="center",
            ha="right",
            color=annotation_color,
        )
    ax.spines[["left", "bottom", "right", "top"]].set_visible(True)

    return ax

import matplotlib.pyplot as plt
import numpy as np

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

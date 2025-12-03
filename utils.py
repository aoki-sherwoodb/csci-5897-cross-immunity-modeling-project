import numpy as np


def get_burden(Y: np.ndarray, nu_A, nu_B, c) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate current and cumulative infections and deaths for pathogens A and B.

    Parameters:
    -----------
    Y : ndarray
        Matrix of simulated compartment values (one column for every timestep)
        Expected compartment order:
            SS, SI, SR, IR, SV, IV, RV, IS, RS, RI, VS, VI, VR, RR, VV, D_A, D_B
            0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,  16
    nu_A : float
        Cost of an infection with pathogen A.
    nu_B : float
        Cost of an infection with pathogen B.
    c : float
        Cost of disease-related mortality.
    Returns:
    --------
    current_infections : ndarray
        Array of total current infections at each timestep.
    cumulative_infections : ndarray
        Array of total cumulative infections at each timestep.
    current_deaths : ndarray
        Array of total current deaths at each timestep.
    total_deaths : ndarray
        Array of total deaths at each timestep.
    """
    cumulative_infections_A, cumulative_infections_B = get_cumulative_infections(Y)
    deaths_A, deaths_B = get_deaths(Y)
    return nu_A * cumulative_infections_A + nu_B * cumulative_infections_B, c * (
        deaths_A + deaths_B
    )


def get_current_infections(Y):
    # Calculate current infections
    IS = Y[7, :]  # Infected with B, Susceptible to A
    IR = Y[3, :]  # Infected with B, Recovered from A
    IV = Y[5, :]  # Infected with A, Vaccinated for B
    SI = Y[1, :]  # Susceptible to B, Infected with A
    RI = Y[9, :]  # Recovered from B, Infected with A
    VI = Y[11, :]  # Vaccinated for A, Infected with B
    current_infections_A = IS + IR + IV  # Infected with A
    current_infections_B = SI + RI + VI  # Infected with B
    return current_infections_A, current_infections_B  # Total currently infected


def get_cumulative_infections(Y):
    # Calculate cumulative infections (ever infected = currently infected + recovered + dead)
    IS = Y[7, :]  # Infected with B, Susceptible to A
    IR = Y[3, :]  # Infected with B, Recovered from A
    IV = Y[5, :]  # Infected with A, Vaccinated for B
    SI = Y[1, :]  # Susceptible to B, Infected with A
    RI = Y[9, :]  # Recovered from B, Infected with A
    VI = Y[11, :]  # Vaccinated for A, Infected with B
    RS = Y[8, :]  # Recovered from B, Susceptible to A
    SR = Y[2, :]  # Susceptible to B, Recovered from A
    RV = Y[6, :]  # Recovered from A, Vaccinated for B
    VR = Y[12, :]  # Vaccinated for A, Recovered from B
    RR = Y[13, :]  # Recovered from both
    DA = Y[15, :]  # Dead from A
    DB = Y[16, :]  # Dead from B
    cumulative_infections_A = IS + IR + IV + RS + RI + RV + RR + DA
    cumulative_infections_B = SI + RI + VI + SR + IR + VR + RR + DB
    return cumulative_infections_A, cumulative_infections_B


def get_deaths(Y):
    return Y[15, :], Y[16, :]

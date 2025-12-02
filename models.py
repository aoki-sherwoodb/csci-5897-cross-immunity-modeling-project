"""
Code for compartmental model of infectious diseases. Each model is a function that takes a current state vector as its first parameter followed by additional model parameters and returns the derivative of the state vector.
"""

import numpy as np


def sir_birth_death(state, beta, gamma, mu_birth, mu_death):
    if state.shape[0] != 3:
        raise ValueError("State be 3D representing S, I, and R populations.")

    x_dot = np.zeros(3)
    x_dot[0] = (
        -(beta * state[0] * state[1]) / state.sum()
        + mu_birth * (state.sum())
        - mu_death * state[0]
    )
    x_dot[1] = (
        (beta * state[0] * state[1]) / state.sum()
        - gamma * state[1]
        - mu_death * state[1]
    )
    x_dot[2] = gamma * state[1] - mu_death * state[2]
    return x_dot


def sir(state, beta, gamma):
    if state.shape[0] != 3:
        raise ValueError("State be 3D representing S, I, and R populations.")

    x_dot = np.zeros(3)
    x_dot[0] = -(beta * state[0] * state[1]) / state.sum()
    x_dot[1] = (beta * state[0] * state[1]) / state.sum() - gamma * state[1]
    x_dot[2] = gamma * state[1]
    return x_dot


def sir_multigroup(
    state: np.ndarray, pC: np.ndarray, gamma: np.ndarray, omega: np.ndarray
):
    """
    SIR model with contact matrix for multiple groups.
    state consists of a row vectors of S, I, R for each group concatenated.
    """
    n_groups = len(state) // 3
    s = state[0:n_groups]
    i = state[n_groups : 2 * n_groups]
    Q = np.diag(s) @ pC @ np.diag(1 / omega) @ i
    s_dot = -Q
    i_dot = Q - np.diag(gamma) @ i
    r_dot = np.diag(gamma) @ i

    return np.hstack((s_dot, i_dot, r_dot))


def sis(state, beta, gamma):
    if state.shape[0] != 2:
        raise ValueError("State be 2D representing S and I populations.")

    x_dot = np.zeros(2)
    x_dot[0] = -(beta * state[0] * state[1]) + gamma * state[1]
    x_dot[1] = (beta * state[0] * state[1]) - gamma * state[1]
    return x_dot


def sir_two_strain(
    state, beta_A, beta_B, gamma_A, gamma_B, mu_A, mu_B, alpha_AB, alpha_BA
):
    """
    Two-strain SIR model with cross immunity.

    State vector (length 17):
        SS, SI, SR, IR, SV, IV, RV, IS, RS, RI, VS, VI, VR, RR, VV, D_A, D_B
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,  16

    params is a dict containing:
        beta_A, beta_B
        gamma_A, gamma_B
        mu_A, mu_B
        alpha_AB, alpha_BA
    """

    # Clip negative values that may arise from RK4 intermediate steps
    # This prevents numerical issues while maintaining biological validity
    state_clipped = np.maximum(state, 0)
    SS, SI, SR, IR, SV, IV, RV, IS, RS, RI, VS, VI, VR, RR, VV, D_A, D_B = state_clipped

    # Calculate total living population for normalization
    N = state_clipped[:-2].sum()

    # Prevent division by zero
    if N < 1e-10:
        return np.zeros(17)

    I_A = IS + IR + IV
    I_B = SI + RI + VI

    # Force of infection terms (normalized by population)
    infection_B = beta_B * SS * I_B / N
    infection_A = beta_A * SS * I_A / N
    infection_B_then_A = beta_A * SR * I_A * (1.0 - alpha_BA) / N
    infection_A_then_B = beta_B * RS * I_B * (1.0 - alpha_AB) / N
    vax_infection_B = beta_B * VS * I_B / N
    vax_infection_A = beta_A * SV * I_A / N

    dSS = -infection_A - infection_B

    # unvax, B then A
    dSI = infection_B - gamma_B * SI - mu_B * SI
    dSR = gamma_B * SI - infection_B_then_A
    dIR = infection_B_then_A - gamma_A * IR - mu_A * IR
    # vax for B then A
    dSV = -vax_infection_A
    dIV = vax_infection_A - gamma_A * IV - mu_A * IV
    dRV = gamma_A * IV
    # unvax, A then B
    dIS = infection_A - gamma_A * IS - mu_A * IS
    dRS = gamma_A * IS - infection_A_then_B
    dRI = infection_A_then_B - gamma_B * RI - mu_B * RI
    # vax for A then B
    dVS = -vax_infection_B
    dVI = vax_infection_B - gamma_B * VI - mu_B * VI
    dVR = gamma_B * VI

    dRR = gamma_A * IR + gamma_B * RI

    dVV = 0.0

    # Death compartments (cumulative deaths)
    dD_A = mu_A * I_A
    dD_B = mu_B * I_B

    return np.array(
        [
            dSS,
            dSI,
            dSR,
            dIR,
            dSV,
            dIV,
            dRV,
            dIS,
            dRS,
            dRI,
            dVS,
            dVI,
            dVR,
            dRR,
            dVV,
            dD_A,
            dD_B,
        ]
    )


def get_two_strain_initial_conditions(v, ve_A, ve_B, n=1000):
    """
    Returns a vector of initial conditions for the two-strain SIR model with the given vaccination parameters.
    Assumes an all-or-nothing vaccine with independent effectiveness against each strain.

    State vector (length 17):
        SS, SI, SR, IR, SV, IV, RV, IS, RS, RI, VS, VI, VR, RR, VV, D_A, D_B
        0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,  16

    Args:
        v: fraction of the population that is vaccinated
        ve_a: vaccine effectiveness against strain A
        ve_b: vaccine effectiveness against strain B
        n: total population size. Optional, default 1000.
    """
    ic = np.zeros(17)
    VS = n * v * ve_A * (1 - ve_B)  # vaccinated against A but not B
    SV = n * v * ve_B * (1 - ve_A)  # vaccinated against B but not A
    VV = n * v * ve_A * ve_B  # vaccinated against both A and B
    SS = n - (VS + SV + VV) - 2  # unvaccinated susceptible
    ic[0] = SS
    ic[1] = 1  # SI
    ic[7] = 1  # IS
    ic[4] = SV
    ic[10] = VS
    ic[14] = VV

    return ic

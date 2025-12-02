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

    State vector (length 11):
        state[0] = SS
        state[1] = SI
        state[2] = IS
        state[3] = II
        state[4] = SR
        state[5] = RS
        state[6] = IR
        state[7] = RI
        state[8] = RR
        state[9] = D_A
        state[10] = D_B

    params is a dict containing:
        beta_A, beta_B
        gamma_A, gamma_B
        mu_A, mu_B
        alpha_AB, alpha_BA
    """

    # Clip negative values that may arise from RK4 intermediate steps
    # This prevents numerical issues while maintaining biological validity
    state_clipped = np.maximum(state, 0)
    SS, SI, IS, II, SR, RS, IR, RI, RR, D_A, D_B = state_clipped

    # Calculate total living population for normalization
    N = state_clipped[:9].sum()

    # Prevent division by zero
    if N < 1e-10:
        return np.zeros(11)

    # Force of infection terms (normalized by population)
    dSS = (-beta_B * SS * (SI + RI) - beta_A * SS * (IS + IR)) / N

    dSI = (
        (beta_B * SS * (SI + RI) / N)
        - gamma_B * SI
        - (beta_A * SI * (IS + IR) / N)
        - mu_B * SI
    )

    dIS = (
        (beta_A * SS * (IS + IR) / N)
        - gamma_A * IS
        - (beta_B * IS * (SI + RI) / N)
        - mu_A * IS
    )

    dSR = gamma_B * SI - beta_A * SR * (IS + IR) / N * (1.0 - alpha_BA)

    dRS = gamma_A * IS - beta_B * RS * (RI + SI) / N * (1.0 - alpha_AB)

    dIR = (
        (beta_A * SR * (IS + IR) * (1.0 - alpha_BA) / N)
        + gamma_B * II
        - gamma_A * IR
        - mu_A * IR
    )

    dRI = (
        (beta_B * RS * (RI + SI) * (1.0 - alpha_AB) / N)
        + gamma_A * II
        - gamma_B * RI
        - mu_B * RI
    )

    dII = (
        (beta_A * SI * (IS + IR) / N)
        + (beta_B * IS * (SI + RI) / N)
        - gamma_B * II
        - gamma_A * II
        - mu_A * II
        - mu_B * II
    )

    dRR = gamma_A * IR + gamma_B * RI

    # Death compartments (cumulative deaths)
    # D_A and D_B track deaths attributable to each strain
    # For co-infected individuals (II), total death rate is (mu_A + mu_B)
    # We attribute this proportionally to each strain
    total_II_deaths = (mu_A + mu_B) * II
    dD_A = mu_A * (IS + IR) + (mu_A / (mu_A + mu_B)) * total_II_deaths
    dD_B = mu_B * (SI + RI) + (mu_B / (mu_A + mu_B)) * total_II_deaths

    return np.array([dSS, dSI, dIS, dII, dSR, dRS, dIR, dRI, dRR, dD_A, dD_B])


def get_two_strain_initial_conditions(v, ve_A, ve_B, n=1000):
    """
    Returns a vector of initial conditions for the two-strain SIR model with the given vaccination parameters.
    Assumes an all-or-nothing vaccine with independent effectiveness against each strain.

    State vector order:
        SS, SI, IS, II, SR, RS, IR, RI, RR, D_A, D_B

    Args:
        v: fraction of the population that is vaccinated
        ve_a: vaccine effectiveness against strain A
        ve_b: vaccine effectiveness against strain B
        n: total population size. Optional, default 1000.
    """
    ic = np.zeros(11)
    RS = n * v * ve_A * (1 - ve_B)  # vaccinated against A but not B
    SR = n * v * ve_B * (1 - ve_A)  # vaccinated against B but not A
    RR = n * v * ve_A * ve_B  # vaccinated against both A and B
    SS = n - (RS + SR + RR) - 2  # unvaccinated susceptible
    ic[0] = SS
    ic[1] = 1
    ic[2] = 1
    ic[4] = SR
    ic[5] = RS
    ic[8] = RR

    return ic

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


def two_strain_rhs(t, y, params):
    """
    Right-hand side of the two-strain SIR model with cross immunity.

    State vector y (length 11):
        y[0] = SS
        y[1] = SI
        y[2] = IS
        y[3] = SR
        y[4] = RS
        y[5] = IR
        y[6] = RI
        y[7] = II
        y[8] = RR
        y[9] = D_A
        y[10] = D_B

    params is a dict containing:
        beta_A, beta_B
        gamma_A, gamma_B
        mu_A, mu_B
        alpha_AB, alpha_BA
    """

    SS, SI, IS, SR, RS, IR, RI, II, RR, D_A, D_B = y

    beta_A = params["beta_A"]
    beta_B = params["beta_B"]
    gamma_A = params["gamma_A"]
    gamma_B = params["gamma_B"]
    mu_A = params["mu_A"]
    mu_B = params["mu_B"]
    alpha_AB = params["alpha_AB"]
    alpha_BA = params["alpha_BA"]

    dSS = -beta_B * SS * (SI + RI) - beta_A * SS * (IS + IR)

    dSI = beta_B * SS * (SI + RI) - gamma_B * SI - beta_A * SI * (IS + IR) - mu_B * SI

    dIS = beta_A * SS * (IS + IR) - gamma_A * IS - beta_B * IS * (SI + RI) - mu_A * IS

    dSR = gamma_B * SI - beta_A * SR * (IS + IR) * (1.0 - alpha_BA)

    dRS = gamma_A * IS - beta_B * RS * (RI + SI) * (1.0 - alpha_AB)

    dIR = (
        beta_A * SR * (IS + IR) * (1.0 - alpha_BA)
        + gamma_B * II
        - gamma_A * IR
        - mu_A * IR
    )

    dRI = (
        beta_B * RS * (RI + SI) * (1.0 - alpha_AB)
        + gamma_A * II
        - gamma_B * RI
        - mu_B * RI
    )

    dII = (
        beta_A * SI * (IS + IR)
        + beta_B * IS * (SI + RI)
        - gamma_B * II
        - gamma_A * II
        - mu_A * II
        - mu_B * II
    )

    dRR = gamma_A * IR + gamma_B * RI

    # death compartments
    dD_A = mu_A * (IS + IR + II)
    dD_B = mu_B * (SI + RI + II)

    return np.array([dSS, dSI, dIS, dSR, dRS, dIR, dRI, dII, dRR, dD_A, dD_B])

"""
Code for compartmental model of infectious diseases. Each model is a function that takes a current state vector as its first parameter followed by additional model parameters and returns the derivative of the state vector.
"""
import numpy as np

def sir_birth_death(state, beta, gamma, mu_birth, mu_death):
    if state.shape[0] != 3:
        raise ValueError("State be 3D representing S, I, and R populations.")
    
    x_dot = np.zeros(3)
    x_dot[0] = -(beta * state[0] * state[1]) / state.sum() + mu_birth * (state.sum()) - mu_death * state[0] 
    x_dot[1] = (beta * state[0] * state[1]) / state.sum() - gamma * state[1] - mu_death * state[1]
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

def sir_multigroup(state: np.ndarray, pC: np.ndarray, gamma: np.ndarray, omega: np.ndarray):
    """
    SIR model with contact matrix for multiple groups.
    state consists of a row vectors of S, I, R for each group concatenated.
    """
    n_groups = len(state) // 3
    s = state[0:n_groups]
    i = state[n_groups:2*n_groups]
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

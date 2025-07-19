# In steps.py

from scipy.optimize import root_scalar
import numpy as np

def solve_Q(P_t, P_Mjt, P_Ljt, omega_jt, K,
            eta, alpha_K, alpha_M, alpha_L, gamma, Q_t):
    def equation(Q):
        lhs = (eta + 1) / eta * (P_t / Q_t**(1/eta)) * Q**(1/eta)
        ratio = (alpha_M * P_Ljt) / (alpha_L * P_Mjt)
        price_term = P_Mjt + P_Ljt * ratio**(1 / (gamma - 1))
        denom = (alpha_M + alpha_L * ratio**(gamma / (1 - gamma)))**(1/gamma)
        bracket_term = (1 - alpha_K * K**gamma * (np.exp(-omega_jt) * Q)**(-gamma))**(1/gamma - 1)
        rhs = np.exp(-omega_jt) * (price_term / denom) * bracket_term
        return lhs - rhs

    result = root_scalar(equation, bracket=[1e-6, 1000], method='brentq')
    if not result.converged:
        raise RuntimeError("Root-finding failed.")
    return result.root

def solve_all_Q(P_t_series, P_M, P_L, omega, K,
                eta, alpha_K, alpha_M, alpha_L, gamma, Q_t_series):
    J, T = P_M.shape
    Q = np.empty((J, T))

    for j in range(J):
        for t in range(T):
            Q[j, t] = solve_Q(
                P_t=P_t_series[t],  # scalar price index at time t
                P_Mjt=P_M[j, t],
                P_Ljt=P_L[j, t],
                omega_jt=omega[j, t],
                K=K[j, t],
                eta=eta,
                alpha_K=alpha_K,
                alpha_M=alpha_M,
                alpha_L=alpha_L,
                gamma=gamma,
                Q_t = Q_t_series[t]
            )

    return Q

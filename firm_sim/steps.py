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

    low_Q = (alpha_K)**(1/gamma) * K * np.exp(omega_jt) + 1e-3
    if gamma<0:
        low_Q = (alpha_K)**(1/gamma) * K * np.exp(omega_jt) - 1
        high_Q = low_Q-1000.0
    else:
        high_Q = low_Q+1000.0
    max_iter = 20
    iter_count = 0

    f_low = equation(low_Q)

    while iter_count < max_iter:

        f_high = equation(high_Q)
        #print(f_low, f_high, low_Q, high_Q, iter_count)
        if np.isnan(f_low) or np.isnan(f_high):
            print(f"[solve_Q] NaN detected at low_Q={low_Q:.4f}, high_Q={high_Q:.4f}")
            return np.nan

        if f_low * f_high < 0:
            break  # sign change found
        #f_low = equation(high_Q)
        high_Q *= 2
        iter_count += 1

    if iter_count == max_iter:
        print(f"[solve_Q] Max bracket expansions reached with no sign change")
        print(iter_count)
        return np.nan

    result = root_scalar(equation, bracket=[low_Q, high_Q], method='brentq')

    if not result.converged:
        print(f"[solve_Q] root_scalar failed to converge ")
        return np.nan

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

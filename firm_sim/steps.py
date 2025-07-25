# In steps.py

from scipy.optimize import root_scalar, minimize_scalar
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

        if np.isnan(f_low) or np.isnan(f_high):
            print(f"[solve_Q] NaN detected at low_Q={low_Q:.4f}, high_Q={high_Q:.4f}")
            return np.nan

        if f_low * f_high < 0:
            break  # sign change found
        high_Q *= 2
        iter_count += 1

    if iter_count == max_iter:
        print(f"[solve_Q] Max bracket expansions reached with no sign change")
        return np.nan

    result = root_scalar(equation, bracket=[low_Q, high_Q], method='brentq')

    if not result.converged:
        print(f"[solve_Q] root_scalar failed to converge ")
        return np.nan

    return result.root

def single_product_q(P_t_series, P_M, P_L, omega, K,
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



def solve_all_bargaining(P_t, P_L, omega_b, K, omega_s, eta,
                         gamma, Q_t, beta, delta, max_iter=50, tol=1e-5):
    """
    P_t:     (T,)         -- aggregate price index over time
    P_L:     (J, T)       -- labor price per firm and time
    omega_b: (J, T)       -- buyer-side productivity shocks
    K:       scalar or (J, T) -- capital input (not used here)
    omega_s: (M, T)       -- seller-side shocks (input-specific, time-varying, common across firms)
    eta:     scalar
    gamma:   scalar
    Q_t:     (T,)         -- aggregate output per time
    beta:    scalar (not used here)
    delta:   scalar
    M:       number of intermediate inputs
    Returns:
        - Pm_star: (J, T, M)
        - mk_star: (J, T, M)
        - Q_star:  (J, T)
        - L_star:  (J, T)
    """
    M = omega_s.shape[0]
    J, T = omega_b.shape
    Pm_star = np.ones((J, T, M))  # Initialize P_m vector
    mk_star = np.zeros((J, T, M))
    Q_star = np.zeros((J, T))
    L_star = np.zeros((J, T))

    for j in range(J):
        for t in range(T):
            P_Ljt = P_L[j, t]
            omega_bjt = omega_b[j, t]
            omega_sjt = omega_s[:, t]  # shape (M,)
            Pt = P_t[t]
            Qt = Q_t[t]

            def compute_Qj(P_m):
                pm_exp = delta / (delta - 1)
                pm_power_sum = np.sum(P_m ** pm_exp)
                outer_exp = gamma / (gamma - 1)
                nested_sum = P_Ljt ** outer_exp + pm_power_sum ** (outer_exp / pm_exp)
                coeff = (eta / (eta + 1)) ** eta
                scale_term = Qt / (Pt ** eta)
                prod_term = np.exp(-omega_bjt) ** eta
                return coeff * scale_term * prod_term * nested_sum ** (eta / outer_exp)

            def compute_mk(P_m):
                Q = compute_Qj(P_m)
                pm_exp = delta / (delta - 1)
                pm_power_sum = np.sum(P_m ** pm_exp)
                term_j = np.array([
                    (P_m[i] ** ((gamma - 1) / (delta - 1))) /
                    ((pm_power_sum ** ((gamma / delta) - 1)) * P_Ljt)
                    for i in range(M)
                ]) ** (1 / (gamma - 1))

                outer_exp = gamma / (gamma - 1)
                nested_sum = P_Ljt ** outer_exp + pm_power_sum ** (outer_exp / pm_exp)
                denom = nested_sum ** (1 / gamma)
                L = Q * np.exp(-omega_bjt) * P_Ljt ** (1 / (gamma - 1)) / denom
                return term_j * L, L

            # Gauss-Seidel loop
            P_m = np.ones(M)
            for it in range(max_iter):
                P_old = P_m.copy()
                for i in range(M):
                    def obj(p_i):
                        P_temp = P_m.copy()
                        P_temp[i] = p_i
                        mk, _ = compute_mk(P_temp)
                        return -(p_i - P_Ljt / omega_sjt[i]) * mk[i]

                    result = minimize_scalar(obj, bounds=(1e-12, 10), method='bounded')
                    if not result.success:
                        raise RuntimeError(f"GS inner failed at firm {j}, time {t}, input {i}")
                    P_m[i] = result.x

                if np.linalg.norm(P_m - P_old) < tol:
                    break

            # Store final results
            Pm_star[j, t, :] = P_m
            mk_star[j, t, :], L_star[j, t] = compute_mk(P_m)
            Q_star[j, t] = compute_Qj(P_m)

    return Pm_star, mk_star, Q_star, L_star

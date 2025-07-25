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


#@profile
def solve_all_bargaining(P_t, P_L, omega_b, K, omega_s, eta,
                         gamma, Q_t, beta, delta, max_iter=1000, tol=1e-12):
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
                return coeff * scale_term * prod_term * nested_sum ** (eta / outer_exp), pm_power_sum,nested_sum

            def compute_mk(P_m, Q, pm_power_sum, nested_sum):

                term_j = np.array([
                    (P_m[i] ** ((gamma - 1) / (delta - 1))) /
                    ((pm_power_sum ** ((gamma / delta) - 1)) * P_Ljt)
                    for i in range(M)
                ]) ** (1 / (gamma - 1))
                denom = nested_sum ** (1 / gamma)
                L = Q * np.exp(-omega_bjt) * P_Ljt ** (1 / (gamma - 1)) / denom
                return term_j * L, L
            def buyer_profit(P_m, Q, nested_sum):
                outer_exp = gamma / (gamma - 1)
                P_input = nested_sum ** (1/outer_exp)

                return np.exp(-omega_bjt)* P_input * Q *(-1.0/(eta+1))
            # Gauss-Seidel loop
            #beta[j] = 0.0
            P_m =  P_Ljt / omega_sjt + 1e-12
            for it in range(max_iter):
                P_old = P_m.copy()
                P_temp = P_m.copy()
                P_outside = P_m.copy()
                for i in range(M):
                    def obj(p_i):
                        P_temp[i] = p_i
                        P_outside[i] = p_i+0.01
                        Q, pm_power_sum, nested_sum = compute_Qj(P_temp)
                        Q_outside, pm_power_sum_outside, nested_sum_outside = compute_Qj(P_outside)
                        mk, _ = compute_mk(P_temp, Q, pm_power_sum, nested_sum)
                        Pib =  buyer_profit(P_temp, Q, nested_sum)
                        Pib_outside = buyer_profit(P_outside, Q_outside, nested_sum_outside)

                        val1 = (p_i - P_Ljt / omega_sjt[i]) * mk[i]
                        val2 = Pib - Pib_outside

                        if val1 <= 0 or val2 <= 0 or np.isnan(val1) or np.isnan(val2):
                            print(f"\n--- Numerical Warning (firm {j}, time {t}, input {i}) ---")
                            print(f"p_i = {p_i}")
                            print(f"min bound = {P_Ljt / omega_sjt[i]}")
                            print(f"mk[i] = {mk[i]}")
                            print(f"val1 = (p_i - P_L/omega_s) * mk = {val1}")
                            print(f"val2 = Pib - Pib_outside = {val2}")
                            print(f"Q = {Q}")
                            print(f"Pib = {Pib}, Pib_outside = {Pib_outside}")
                            print("Returning np.inf to avoid log issues.")
                            return np.inf

                        return  -(((p_i - P_Ljt / omega_sjt[i]) * mk[i]) ** (1-beta[j])) * ((Pib-Pib_outside) **beta[j])
                        #return -(1-beta[j])*np.log((p_i - P_Ljt / omega_sjt[i]) * mk[i]) - beta[j]*np.log(Pib-Pib_outside)
                    min = P_Ljt / omega_sjt[i]
                    result = minimize_scalar(obj, bounds=(min, 10*min), method='bounded')
                    if not result.success:
                       raise RuntimeError(f"GS inner failed at firm {j}, time {t}, input {i}")
                    P_m[i] =  result.x
                    #grid = np.linspace(min+1e-8 , 2 * min, 10000)
                    #vals = [obj(x) for x in grid]
                    #P_m[i] = grid[np.argmin(vals)]
                    print(P_m[i], min, P_m[i]/min, beta[j], i, t, np.linalg.norm(P_m - P_old), it)
                if np.linalg.norm(P_m - P_old) < tol:
                    break

            # Store final results

            Pm_star[j, t, :] = P_m
            Q_star[j, t], pm_power_sum, nested_sum = compute_Qj(P_m)
            mk_star[j, t, :], L_star[j, t] = compute_mk(P_m,Q_star[j,t], pm_power_sum, nested_sum)


    return Pm_star, mk_star, Q_star, L_star

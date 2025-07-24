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


def solve_QPm(P_t, P_Ljt, omega_b_jt, K, omega_s_jt,
              eta, alpha_K, alpha_M, alpha_L, gamma, Q_t, beta, delta):

    def compute_Qj(P_m):
        pm_exponent = delta / (delta - 1)
        pm_power_sum = P_m ** pm_exponent  # scalar since P_m is scalar

        outer_exponent = gamma / (gamma - 1)
        nested_sum = P_Ljt ** outer_exponent + pm_power_sum ** (outer_exponent / pm_exponent)

        coeff = (eta / (eta + 1)) ** eta
        scale_term = Q_t / P_t ** eta
        productivity_term = np.exp(-omega_b_jt) ** eta

        Q = coeff * scale_term * productivity_term * nested_sum ** (eta / outer_exponent)
        return Q

    def compute_mk(P_m):
        Q = compute_Qj(P_m)
        pm_exponent = delta / (delta - 1)
        pm_power_sum = P_m ** pm_exponent

        term_j = (
            (P_m ** ((gamma - 1) / (delta - 1))) /
            ((pm_power_sum ** ((gamma / delta) - 1)) * P_Ljt)
        ) ** (1 / (gamma - 1))

        outer_exponent = gamma / (gamma - 1)
        nested_sum = P_Ljt ** outer_exponent + pm_power_sum ** (outer_exponent / pm_exponent)
        denom = nested_sum ** (1 / gamma)

        mk = Q * np.exp(-omega_b_jt) * term_j * P_Ljt ** (1 / (gamma - 1)) / denom
        return mk

    def input_price_objective(P_m):
        mk = compute_mk(P_m)
        return -(P_m - P_Ljt / omega_s_jt) * mk  # negative for maximization

    # Bound P_m to avoid invalid values (e.g., zero or negative)
    result = minimize_scalar(input_price_objective, bounds=(1e-6, 10), method='bounded')

    if not result.success:
        raise ValueError("Optimization failed")

    Pm_star = result.x
    mk_star = compute_mk(Pm_star)
    Q_star = compute_Qj(Pm_star)

    return {
        "Pm_star": Pm_star,
        "mk_star": mk_star,
        "Q_star": Q_star
    }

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
                    gamma, Q_t, beta, delta):
    """
    P_t: (T,)               -- price index over time
    P_L: (J, T)             -- labor price per firm and time
    omega_b: (J, T)         -- buyer-side productivity shocks
    omega_s: (J, T)         -- seller-side productivity shocks
    Q_t: (T,)               -- aggregate output per time
    K: scalar or (J, T)     -- capital input
    Returns:
        - Pm_star: (J, T)
        - mk_star: (J, T)
        - Q_star:  (J, T)
    """

    J, T = omega_b.shape
    P, _ = omega_s.shape
    Pm_star = np.zeros((J, T))
    mk_star = np.zeros((J, T))
    Q_star = np.zeros((J, T))
    L_star = np.zeros((J, T))

    def make_functions(P_Ljt, omega_bjt, omega_sjt, Pt, Qt):

        def compute_Qj(P_m):
            pm_exponent = delta / (delta - 1)
            pm_power_sum = P_m ** pm_exponent

            outer_exponent = gamma / (gamma - 1)
            nested_sum = P_Ljt ** outer_exponent + pm_power_sum ** (outer_exponent / pm_exponent)

            coeff = (eta / (eta + 1)) ** eta
            scale_term = Qt / Pt ** eta
            productivity_term = np.exp(-omega_bjt) ** eta
            return coeff * scale_term * productivity_term * nested_sum ** (eta / outer_exponent)

        def compute_mk(P_m):
            Q = compute_Qj(P_m)
            pm_exponent = delta / (delta - 1)
            pm_power_sum = P_m ** pm_exponent

            term_j = (
                (P_m ** ((gamma - 1) / (delta - 1))) /
                ((pm_power_sum ** ((gamma / delta) - 1)) * P_Ljt)
            ) ** (1 / (gamma - 1))

            outer_exponent = gamma / (gamma - 1)
            nested_sum = P_Ljt ** outer_exponent + pm_power_sum ** (outer_exponent / pm_exponent)
            denom = nested_sum ** (1 / gamma)
            L = Q * np.exp(-omega_bjt) * (P_Ljt ** (1 / (gamma - 1))) / denom
            return term_j*L, L

        def objective(P_m):
            mk, _ = compute_mk(P_m)
            return -(P_m - P_Ljt / omega_sjt) * mk

        return compute_Qj, compute_mk, objective
    coeff = (eta / (eta + 1)) ** eta


    for j in range(J):
        for t in range(T):
            P_Ljt = P_L[j, t]
            omega_bjt = omega_b[j, t]
            omega_sjt = omega_s[0, t] #! TODO fix for multiple P
            Pt = P_t[t]
            Qt = Q_t[t]
            scale_term = Qt / Pt ** eta

            compute_Qj, compute_mk, objective = make_functions(
                P_Ljt, omega_bjt, omega_sjt, Pt, Qt
            )

            result = minimize_scalar(objective, bounds=(1e-6, 10), method='bounded')
            if not result.success:
                raise ValueError(f"Optimization failed for firm {j}, time {t}")

            Pm_opt = result.x
            Pm_star[j, t] = Pm_opt
            mk_star[j, t], L_star[j,t] = compute_mk(Pm_opt)
            Q_star[j, t] = compute_Qj(Pm_opt)

            productivity_term = np.exp(-omega_bjt) ** (1+eta)
            pm_exponent = delta / (delta - 1)

            pm_power_sum = Pm_opt ** pm_exponent
            outer_exponent = gamma / (gamma - 1)
            nested_sum = P_Ljt ** outer_exponent + pm_power_sum ** (outer_exponent / pm_exponent)
            mk = (nested_sum)**((eta-1/(gamma-1))/outer_exponent)
            mk = mk* coeff * scale_term* productivity_term
            mk = mk/Pm_opt

            Q = ((L_star[j,t] ** gamma + mk_star[j,t]**gamma)**(1/gamma))*np.exp(omega_bjt)
            Q_o = ((L_star[j,t] ** gamma + mk**gamma)**(1/gamma))*np.exp(omega_bjt)
            print(mk, mk_star[j,t], Q, Q_star[j,t], Q_o)
    return Pm_star, mk_star, Q_star, L_star

# In steps.py

from firm_sim.model import Model
from scipy.optimize import root_scalar, root
import numpy as np
from joblib import Parallel, delayed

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

    def compute_firm_timepath(j, P_L, omega_b, omega_s, P_t, Q_t, beta,
                              eta, gamma, delta, max_retries=10):

        T = P_L.shape[1]
        M = omega_s.shape[0]
        Pm_j = np.ones((T, M))
        mk_j = np.zeros((T, M))
        Q_j = np.zeros(T)
        L_j = np.zeros(T)

        for t in range(T):
            P_Ljt = P_L[j, t]
            omega_bjt = omega_b[j, t]
            omega_sjt = omega_s[:, t]  # shape (M,)
            Pt = P_t[t]
            Qt = Q_t[t]
            model = Model(delta, gamma, beta[j], eta, Qt, Pt, omega_bjt, P_Ljt)
            mc_k = P_Ljt / omega_sjt
            P_js = mc_k * 1.01
            attempt = 0

            while attempt < max_retries:
                try:
                    P_m = model.solve_prices(mc_k, P_js)
                    break
                except RuntimeError as e:
                    print(f"[Attempt {j}-{t}-{attempt+1}] Solver failed: {e}")
                    P_js = mc_k * 1.1 * (attempt + 1)
                    attempt += 1
            else:
                raise RuntimeError(f"Failed to solve firm {j}, time {t} after {max_retries} retries.")

            Pm_j[t, :] = P_m
            Q_j[t] = model.solution_Q(P_m)
            L_j[t] = model.solution_l(P_m)
            mk_j[t, :] = model.solution_m(P_m)

        return j, Pm_j, mk_j, Q_j, L_j

    results = Parallel(n_jobs=-1)(
        delayed(compute_firm_timepath)(
            j, P_L, omega_b, omega_s, P_t, Q_t, beta, eta, gamma, delta
        ) for j in range(P_L.shape[0])
    )
    for j, Pm_j, mk_j, Q_j, L_j in results:
        Pm_star[j] = Pm_j
        mk_star[j] = mk_j
        Q_star[j] = Q_j
        L_star[j] = L_j

    return Pm_star, mk_star, Q_star, L_star


def solve_all_bargaining_network(P_t, P_L, omega_b, K, omega_s, eta,
                         gamma, Q_t, beta, delta,network, max_iter=1000, tol=1e-12):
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

    def compute_firm_timepath(j, P_L, omega_b, omega_s, P_t, Q_t, beta,
                              eta, gamma, delta, network, max_retries=10):

        T = P_L.shape[1]
        M = omega_s.shape[0]
        Pm_j = np.ones((T, M))
        mk_j = np.zeros((T, M))
        Q_j = np.zeros(T)
        L_j = np.zeros(T)

        for t in range(T):
            P_Ljt = P_L[j, t]
            omega_bjt = omega_b[j, t]

            omega_sjt = np.einsum('ps,ps->p', omega_s[:,:,t], network[:,:,j]) # shape (M,)
            assert omega_sjt.shape == (M,)
            Pt = P_t[t]
            Qt = Q_t[t]
            model = Model(delta, gamma, beta[j], eta, Qt, Pt, omega_bjt, P_Ljt)
            mc_k = P_Ljt / omega_sjt
            P_js = mc_k * 1.01
            attempt = 0

            while attempt < max_retries:
                try:
                    P_m = model.solve_prices(mc_k, P_js)
                    break
                except RuntimeError as e:
                    print(f"[Attempt {j}-{t}-{attempt+1}] Solver failed: {e}")
                    P_js = mc_k * 1.1 * (attempt + 1)
                    attempt += 1
            else:
                raise RuntimeError(f"Failed to solve firm {j}, time {t} after {max_retries} retries.")

            Pm_j[t, :] = P_m
            Q_j[t] = model.solution_Q(P_m)
            L_j[t] = model.solution_l(P_m)
            mk_j[t, :] = model.solution_m(P_m)

        return j, Pm_j, mk_j, Q_j, L_j

    results = Parallel(n_jobs=-1)(
        delayed(compute_firm_timepath)(
            j, P_L, omega_b, omega_s, P_t, Q_t, beta, eta, gamma, delta, network
        ) for j in range(P_L.shape[0])
    )
    for j, Pm_j, mk_j, Q_j, L_j in results:
        Pm_star[j] = Pm_j
        mk_star[j] = mk_j
        Q_star[j] = Q_j
        L_star[j] = L_j

    EM_star = Pm_star*mk_star


    P_S = np.einsum('jtp,psj->pts', EM_star, network)/(np.einsum('jtp,psj->pts', mk_star, network)+1e-12)


    return Pm_star, mk_star, Q_star, L_star, P_S

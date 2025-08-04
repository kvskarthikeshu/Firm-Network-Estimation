# In steps.py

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



class Model:
    def __init__(self, delta, gamma, beta, eta, Q_s, P_s, omega, P_L):
        # Parameter validation
        self._validate_parameters(delta, gamma, beta, eta, P_L)

        # Assign parameters
        self.delta = delta
        self.gamma = gamma
        self.beta = beta
        self.eta = eta
        self.Q_s = Q_s
        self.P_s = P_s
        self.omega = omega
        self.P_L = P_L
        self.outer_expo = gamma/(gamma-1)
        self.inner_expo = delta/(delta-1)
        self.scale = self._scale()
    def _scale(self):
        return (self.Q_s * np.exp(-self.eta * self.omega)
        * (self.eta / (self.eta + 1)) ** self.eta
        / self.P_s ** self.eta)

    def _validate_parameters(self, delta, gamma, beta, eta, P_L):
        assert 0 < delta < 1, f"delta must be in (0, 1), got {delta}"
        assert 0 < gamma < 1, f"gamma must be in (0, 1), got {gamma}"
        assert 0 <= beta <= 1, f"beta must be in (0, 1), got {beta}"
        assert eta < -1, f"eta must be less than -1, got {eta}"
        assert P_L > 0, f"P_L must be greater than 0, got {P_L}"

    def composite_input(self, M_js):
        return np.sum(M_js ** self.delta) ** (1 / self.delta)

    def output(self, L, M_js):
        M = self.composite_input(M_js)
        CES = (L ** self.gamma + M ** self.gamma) ** (1 / self.gamma)
        return np.exp(self.omega) * CES

    def price(self, L, M_js):
        q = self.output(L, M_js)
        return self.P_s * (q / self.Q_s) ** (1 / self.eta)

    def profit(self, L, M_js, P_js):
        q = self.output(L, M_js)
        p = self.price(L, M_js)
        cost = self.P_L * L + np.sum(P_js * M_js)
        return p * q - cost

    def objective(self, L, M_js, P_js):

        return self.profit(L, M_js, P_js)

    def P_M(self, P_js):
        return np.sum(P_js ** self.inner_expo) ** (1 / self.inner_expo)

    def pjinput(self, P_js, P_M=None):
        if P_M is None:
                P_M = self.P_M(P_js)
        return (self.P_L ** self.outer_expo + P_M ** self.outer_expo) ** (1 / self.outer_expo)

    def solution_Q(self, P_js):

        return self.scale * self.pjinput(P_js) ** self.eta

    def solution_l(self, P_js):
        return (
            self.solution_Q(P_js)
            * np.exp(-self.omega)
            * (self.P_L / self.pjinput(P_js)) ** (1 / (self.gamma - 1))
        )

    def solution_m(self, P_js):
        l = self.solution_l(P_js)

        num = P_js ** (1 / (self.delta - 1))

        denom = np.sum(P_js ** self.inner_expo)
        denom = denom ** ((self.gamma / self.delta - 1) / (self.gamma - 1))
        denom *= self.P_L ** (1 / (self.gamma - 1))
        return l * num / denom

    def supplier_gft(self, mc_k, P_js, j):
        return self.solution_m(P_js)[j]*(P_js[j]-mc_k)

    def buyer_gft(self,j, P_js, mc_k):

        profit = (-1/(1+self.eta))*self.scale*(np.exp(-self.omega))*(self.pjinput(P_js) ** (self.eta+1) )

        outside_P_js = P_js.copy()
        outside_P_js[j] = mc_k*10.2

        outside_profit = (-1/(1+self.eta))*self.scale*(np.exp(-self.omega))*(self.pjinput(outside_P_js) ** (self.eta+1) )

        return profit-outside_profit

    def bargaining(self, P_js, j, mc_k):
        return (self.supplier_gft(mc_k,P_js,j)**(1-self.beta))*((self.buyer_gft(j,P_js, mc_k))**self.beta)

    def share_inter(self, P_M, pjinput):
        return (P_M/pjinput)**self.outer_expo

    def share_input(self, P_js, j):
        return (P_js[j]**self.inner_expo)/np.sum(P_js**self.inner_expo)

    def epsilon(self, share_inter, share_input):


        return ( - (self.eta - 1/(self.gamma-1))*share_inter*share_input
                - 1/(self.delta-1)
                + (self.gamma-self.delta)/((self.gamma-1)*(self.delta-1))*share_input
        )

    def theta_js(self, P_js, j, mc_k, share_inter, share_input, Pjinput=None):
        #term = (-1/(1+self.eta))*self.scale*(np.exp(-self.omega))
        if Pjinput is None:
                Pjinput = self.pjinput(P_js)

        profit = (Pjinput ** (self.eta+1) )

        outside_P_js = P_js.copy()
        outside_P_js[j] = mc_k*10.0

        outside_profit = (self.pjinput(outside_P_js) ** (self.eta+1) )
        if self.beta>=1.0:
            self.beta = self.beta-1e-6
        return ( (self.beta/(self.beta-1)) * (1+ self.eta) * profit*
                share_inter*share_input/(profit-outside_profit)
        )

    def solve_prices(self, mc_k, P_js):

        n = len(P_js)

        def F(P):

            F_vals =[]
            P_M = self.P_M(P)
            Pjinput = self.pjinput(P, P_M)
            Share_inter = self.share_inter(P_M, Pjinput)
            for j in range(n):
                try:
                    Share_input = self.share_input(P,j)
                    eps_j = self.epsilon(Share_inter,Share_input)
                    theta_j = self.theta_js(P,j, mc_k[j], Share_inter, Share_input, Pjinput)
                    if abs(eps_j - 1) < 1e-4:
                        return np.ones_like(P) * 1e6
                    num = theta_j+eps_j
                    denom = num-1
                    price_rhs = (num/denom) * mc_k[j]
                    F_vals.append(price_rhs - P[j].item())
                except Exception:
                    return np.ones_like(P) * 1e6

            return np.array(F_vals)

        result = root(F, P_js, method='hybr')
        residual_norm = np.linalg.norm(result.fun)
        if result.success or residual_norm < 1e-6:
            return result.x
        else:
            print("Residuals at failure:", result.fun)
            raise RuntimeError(f"Root-finding failed: {result.message}")

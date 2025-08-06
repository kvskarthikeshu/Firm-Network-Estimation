from scipy.optimize import root
import numpy as np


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
        outside_P_js[j] = mc_k*1.2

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
        outside_P_js[j] = mc_k*1.2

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

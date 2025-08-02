from scipy.optimize import minimize
import numpy as np
from scipy.optimize import root

# TODO Plot the prices as a function of baragining power and the price of outsiide option
# TODO Take this mode to proper place sa in poper simulation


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

    def pjinput(self, P_js):

        return (self.P_L ** self.outer_expo + self.P_M(P_js) ** self.outer_expo) ** (1 / self.outer_expo)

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

    def epsilon(self, P_js, j):

        share_inter = (self.P_M(P_js)/self.pjinput(P_js))**self.outer_expo

        share_input = (P_js[j]**self.inner_expo)/np.sum(P_js**self.inner_expo)

        return ( - (self.eta - 1/(self.gamma-1))*share_inter*share_input
                - 1/(self.delta-1)
                + (self.gamma-self.delta)/((self.gamma-1)*(self.delta-1))*share_input
        )

    def theta_js(self, P_js, j, mc_k):

        share_inter = (self.P_M(P_js)/self.pjinput(P_js))**self.outer_expo

        share_input = (P_js[j]**self.inner_expo)/np.sum(P_js**self.inner_expo)


        profit = (-1/(1+self.eta))*self.scale*(np.exp(-self.omega))*(self.pjinput(P_js) ** (self.eta+1) )

        outside_P_js = P_js.copy()
        outside_P_js[j] = mc_k*1.1

        outside_profit = (-1/(1+self.eta))*self.scale*(np.exp(-self.omega))*(self.pjinput(outside_P_js) ** (self.eta+1) )
        if self.beta>=1.0:
            self.beta = self.beta-1e-6



        return ( (self.beta/(self.beta-1)) * (1+ self.eta) * profit*
                share_inter*share_input/(profit-outside_profit)
        )

    def solve_prices(self, mc_k, P_js):

        n = len(P_js)

        def F(P):

            F_vals =[]

            for j in range(n):

                try:
                    eps_j = model.epsilon(P, j).item()
                    theta_j = model.theta_js(P,j, mc_k[j]).item()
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

        if result.success:
            return result.x
        else:
            print("Residuals at failure:", result.fun)
            raise RuntimeError(f"Root-finding failed: {result.message}")
# Example setup
gamma = 0.8
delta = 0.4
eta =  -1.5
beta = 0.5

Q_s = np.array([10.0])
P_s = np.array([5.0])
omega = np.array([0.1])
P_L = np.array([1.0])

model = Model(delta, gamma, beta, eta, Q_s, P_s, omega, P_L)

# Initialize variables

L = np.array([3.0])

P_js = np.array([2.0, 1.2, 0.9, 1.1, 7.0])
mc_k = 0.9*P_js
n_inputs = len(P_js)
M_js = np.ones(n_inputs)
P_js = model.solve_prices(mc_k, P_js)
def scipy_objective(x_np):

    x = np.exp(x_np)
    L = x[0]
    M_js = x[1:]
    profit = model.objective(L, M_js, P_js)
    return -profit

x0 = np.ones(n_inputs + 1, dtype=np.float64)

res = minimize(
    fun=lambda x: scipy_objective(x),
    x0=x0
)
print(res)
opt_L = np.exp(res.x[0])
opt_M_js = np.exp(res.x[1:])
final_profit = -res.fun
M_s = model.solution_m(P_js)
L_s = model.solution_l(P_js)
print("Optimal L:", opt_L)
print("Solution L =", model.solution_l(P_js))
print("Optimal M_js:", opt_M_js)
print("Solution M =", model.solution_m(P_js))
print("Maximum Profit:", final_profit)
print("Profit =", model.profit(L_s, M_s, P_js))
print("Bagaining", model.bargaining(P_js, 0, mc_k[0]))
print("Prices", model.solve_prices(mc_k, P_js))

from scipy.optimize import root_scalar

def solve_price_0(model, mc_k, P_init, j):
    mc_0 = mc_k[j].item()
    P_fixed = P_init.copy()# full P_js vector

    def f(p0_val):
        P_trial = P_fixed.copy()
        P_trial[j] = p0_val  # only update P_0
        try:
            eps = model.epsilon(P_trial, j).item()
            if abs(eps - 1) < 1e-4:
                return 1e6  # avoid division blow-up
            rhs = (eps / (eps - 1)) * mc_0
            return rhs - p0_val
        except Exception:
            return 1e6

    result = root_scalar(f, bracket=[mc_0 , 100.0], method='brentq')

    if result.converged:
        return result.root
    else:
        raise RuntimeError("Failed to solve for P_0")

for j in range(n_inputs):
    print(solve_price_0(model, mc_k, P_js, j))

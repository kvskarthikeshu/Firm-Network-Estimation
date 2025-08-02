from scipy.optimize import minimize
import numpy as np
from scipy.optimize import root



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
        # Same as profit (could be aliased if desired)
        return self.profit(L, M_js, P_js)

    def P_M(self, P_js):
        exp = self.delta / (self.delta - 1)
        return np.sum(P_js ** exp) ** (1 / exp)

    def pjinput(self, P_js):
        exp = self.gamma / (self.gamma - 1)
        return (self.P_L ** exp + self.P_M(P_js) ** exp) ** (1 / exp)

    def solution_Q(self, P_js):
        scale = (
            self.Q_s * np.exp(-self.eta * self.omega)
            * (self.eta / (self.eta + 1)) ** self.eta
            / self.P_s ** self.eta
        )
        return scale * self.pjinput(P_js) ** self.eta

    def solution_l(self, P_js):
        return (
            self.solution_Q(P_js)
            * np.exp(-self.omega)
            * (self.P_L / self.pjinput(P_js)) ** (1 / (self.gamma - 1))
        )

    def solution_m(self, P_js):
        l = self.solution_l(P_js)
        num = P_js ** (1 / (self.delta - 1))
        denom_exp = self.delta / (self.delta - 1)
        denom = np.sum(P_js ** denom_exp)
        denom = denom ** ((self.gamma / self.delta - 1) / (self.gamma - 1))
        denom *= self.P_L ** (1 / (self.gamma - 1))
        return l * num / denom

    def supplier_gft(self, mc_k, P_js, j):
        return self.solution_m(P_js)[j]*(P_js[j]-mc_k)

    def buyer_gft(self,j, P_js, mc_k):
        scale = (
            self.Q_s * np.exp(-self.eta * self.omega)
            * (self.eta / (self.eta + 1)) ** self.eta
            / self.P_s ** self.eta
        )

        profit = (-1/(1+self.eta))*scale*(np.exp(-self.omega))*(self.pjinput(P_js) ** (self.eta+1) )

        outside_P_js = P_js.copy()
        outside_P_js[j] = mc_k*12.0

        outside_profit = (-1/(1+self.eta))*scale*(np.exp(-self.omega))*(self.pjinput(outside_P_js) ** (self.eta+1) )

        return profit-outside_profit

    def bargaining(self, P_js, j, mc_k):
        return (self.supplier_gft(mc_k,P_js,j)**(1-self.beta))*((self.buyer_gft(j,P_js, mc_k))**self.beta)

    def epsilon(self, P_js, j):
        expo = self.gamma/(self.gamma-1)
        share_inter = (self.P_M(P_js)/self.pjinput(P_js))**expo
        inner_expo = self.delta/(self.delta-1)
        share_input = (P_js[j]**inner_expo)/np.sum(P_js**inner_expo)

        return ( - (self.eta - 1/(self.gamma-1))*share_inter*share_input
                - 1/(self.delta-1)
                + (self.gamma-self.delta)/((self.gamma-1)*(self.delta-1))*share_input
        )

    def theta_js(self, P_js, j, mc_k):
        expo = self.gamma/(self.gamma-1)
        share_inter = (self.P_M(P_js)/self.pjinput(P_js))**expo
        inner_expo = self.delta/(self.delta-1)
        share_input = (P_js[j]**inner_expo)/np.sum(P_js**inner_expo)

        scale = (
            self.Q_s * np.exp(-self.eta * self.omega)
            * (self.eta / (self.eta + 1)) ** self.eta
            / self.P_s ** self.eta
        )

        profit = (-1/(1+self.eta))*scale*(np.exp(-self.omega))*(self.pjinput(P_js) ** (self.eta+1) )

        outside_P_js = P_js.copy()
        outside_P_js[j] = mc_k*12.0

        outside_profit = (-1/(1+self.eta))*scale*(np.exp(-self.omega))*(self.pjinput(outside_P_js) ** (self.eta+1) )
        if self.beta>=1.0:
            self.beta = self.beta-1e-6

        return ( (self.beta/(self.beta-1)) * (1+ self.eta) * profit*
                share_inter*share_input/(profit-outside_profit)
        )
# Example setup
gamma = 0.8
delta = 0.4
eta =  -1.5
beta = 0.1

Q_s = np.array([10.0])
P_s = np.array([5.0])
omega = np.array([0.1])
P_L = np.array([1.0])

model = Model(delta, gamma, beta, eta, Q_s, P_s, omega, P_L)

# Initialize variables

L = np.array([3.0])

P_js = np.array([2.0, 1.2, 0.9, 1.1])
mc_k = 0.9*P_js
n_inputs = len(P_js)
M_js = np.ones(n_inputs)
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
print("Solution L =", model.solution_l(P_js).item())
print("Optimal M_js:", opt_M_js)
print("Solution M =", model.solution_m(P_js))
print("Maximum Profit:", final_profit)
print("Profit =", model.profit(L_s, M_s, P_js).item())
print("Bagaining", model.bargaining(P_js, 0, mc_k[0]))

P_js = np.array([2.0, 1.2, 0.9, 1.1])
def optimize_price_j(model, P_js_tensor, j, mc_k):
    # Clone input tensor
    P_js = P_js_tensor.copy()

    # Define bounds for scalar optimization (wrapped in list)
    bounds = [(mc_k, 10.0)]

    # Initial guess: current value of P_js[j]
    x0 = [mc_k+0.01]

    # Objective function for minimize (input is a 1D array)
    def objective(p_j_array):
        p_j_value = p_j_array[0]
        P_js_local = P_js.copy()
        P_js_local[j] = p_j_value

        value = model.bargaining(P_js_local, j, mc_k)
        return -value  # negate for maximization


    # Run the optimizer
    result = minimize(objective, x0=x0, bounds=bounds, method='Powell')

    if result.success:
        optimal_price = result.x[0]
        max_value = -result.fun
        return optimal_price, max_value
    else:
        raise RuntimeError("Optimization failed: " + result.message)


for j in range(n_inputs):
    optimal_Pj, max_bargaining_val = optimize_price_j(model, P_js, j, mc_k[j])

    print(f"Optimal P[{j}] = {optimal_Pj:.4f}")
    print(f"Maximized bargaining value = {max_bargaining_val:.4f}")


#    P_test = P_js.clone()
#    P_test[j] = test_p
#    print(f"P = {test_p:.2f} → Bargaining = {model.bargaining(P_test, j, mc_k[j]).item():.4f}")
P_js = np.array([2.0, 1.2, 0.9, 1.1])
def optimize_all_prices_gauss_seidel(model, P_js_init, mc_ks, tol=1e-5, max_iter=100):
    P_js = P_js_init
    n = len(P_js)

    for iteration in range(max_iter):
        P_old = P_js.copy()

        for j in range(n):
            mc_k = mc_ks[j]  # marginal cost for supplier j
            P_j_opt, _ = optimize_price_j(model, P_js, j, mc_k)  # single-variable opt
            P_js[j] = 0.5*P_j_opt+0.5*P_js[j]

        # Check for convergence
        if np.linalg.norm(P_js - P_old) < tol:

            print(f"Converged in {iteration+1} iterations.")
            break


    return P_js

print(optimize_all_prices_gauss_seidel(model, P_js, mc_k))
P_js = np.array([2.0, 1.2, 0.9, 1.1])
def solve_prices_via_root(model, mc_k_tensor, P_init_tensor):
    # Convert inputs to numpy
    mc_k = mc_k_tensor
    P0 = P_init_tensor
    n = len(P0)

    def F(P_np):
        P = P_np
        F_vals =[]

        for j in range(n):
            #theta_j = model.theta_js(P,j, mc_k[j]).item()
            #print(theta_j)
            try:
                eps_j = model.epsilon(P, j).item()
                theta_j = model.theta_js(P,j, mc_k[j]).item()
                if abs(eps_j - 1) < 1e-4:
                    return np.ones_like(P_np) * 1e6  # avoid divide by 0 or blow-up
                num = theta_j+eps_j
                denom = num-1
                price_rhs = (num/denom) * mc_k[j]
                F_vals.append(price_rhs - P[j].item())
            except Exception:
                return np.ones_like(P_np) * 1e6  # return huge residuals on failure

        return np.array(F_vals)

    result = root(F, P0, method='hybr')

    if result.success:
        return result.x
    else:
        print("Residuals at failure:", result.fun)
        raise RuntimeError(f"Root-finding failed: {result.message}")

print(solve_prices_via_root(model, mc_k, P_js))
j = 2
P_js = np.array([2.0, 1.2, 0.9, 1.1])
m1 = model.solution_m(P_js)
pp = P_js.copy()
pp[j] = pp[j] + 1e-12
m2 = model.solution_m(pp)

approx_grad = (m2 - m1) / 1e-12
print(f"Numerical gradient ≈ ∂m/∂P_{j}:", approx_grad)

print(model.epsilon(P_js,j), model.epsilon(P_js,j)*m1[j]/P_js[j])

from scipy.optimize import root_scalar

def solve_price_0(model, mc_k_tensor, P_init_tensor, j):
    mc_0 = mc_k_tensor[j].item()
    P_fixed = P_init_tensor.copy()# full P_js vector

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

    result = root_scalar(f, bracket=[mc_0 * 1.01, 10.0], method='brentq')

    if result.converged:
        return result.root
    else:
        raise RuntimeError("Failed to solve for P_0")

for j in range(n_inputs):
    print(solve_price_0(model, mc_k, P_js, j))

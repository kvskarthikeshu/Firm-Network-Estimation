import torch
from torch.autograd import grad
from scipy.optimize import minimize, Bounds
import numpy as np

# I want to solve profit maximization and compare it with the actual solution
# Lets start with Q
# Lets do P
# Lets do composite input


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
        return torch.sum(M_js ** self.delta) ** (1 / self.delta)

    def output(self, L, M_js):
        M = self.composite_input(M_js)
        CES = (L ** self.gamma + M ** self.gamma) ** (1 / self.gamma)
        return torch.exp(self.omega) * CES

    def price(self, L, M_js):
        q = self.output(L, M_js)
        return self.P_s * (q / self.Q_s) ** (1 / self.eta)

    def profit(self, L, M_js, P_js):
        q = self.output(L, M_js)
        p = self.price(L, M_js)
        cost = self.P_L * L + torch.sum(P_js * M_js)
        return p * q - cost

    def objective(self, L, M_js, P_js):
        # Same as profit (could be aliased if desired)
        return self.profit(L, M_js, P_js)

    def P_M(self, P_js):
        exp = self.delta / (self.delta - 1)
        return torch.sum(P_js ** exp) ** (1 / exp)

    def pjinput(self, P_js):
        exp = self.gamma / (self.gamma - 1)
        return (self.P_L ** exp + self.P_M(P_js) ** exp) ** (1 / exp)

    def solution_Q(self, P_js):
        scale = (
            self.Q_s * torch.exp(-self.eta * self.omega)
            * (self.eta / (self.eta + 1)) ** self.eta
            / self.P_s ** self.eta
        )
        return scale * self.pjinput(P_js) ** self.eta

    def solution_l(self, P_js):
        return (
            self.solution_Q(P_js)
            * torch.exp(-self.omega)
            * (self.P_L / self.pjinput(P_js)) ** (1 / (self.gamma - 1))
        )

    def solution_m(self, P_js):
        l = self.solution_l(P_js)
        num = P_js ** (1 / (self.delta - 1))
        denom_exp = self.delta / (self.delta - 1)
        denom = torch.sum(P_js ** denom_exp)
        denom = denom ** ((self.gamma / self.delta - 1) / (self.gamma - 1))
        denom *= self.P_L ** (1 / (self.gamma - 1))
        return l * num / denom

    def supplier_gft(self, mc_k, P_js, j):
        return self.solution_m(P_js)[j]*(P_js[j]-mc_k)

    def buyer_gft(self,j, P_js, mc_k):
        scale = (
            self.Q_s * torch.exp(-self.eta * self.omega)
            * (self.eta / (self.eta + 1)) ** self.eta
            / self.P_s ** self.eta
        )

        profit = (-1/(1+self.eta))*scale*(torch.exp(-self.omega))*(self.pjinput(P_js) ** (self.eta+1) )

        outside_P_js = P_js.clone()
        outside_P_js[j] = mc_k*12.0

        outside_profit = (-1/(1+self.eta))*scale*(torch.exp(-self.omega))*(self.pjinput(outside_P_js) ** (self.eta+1) )

        return profit-outside_profit

    def bargaining(self, P_js, j, mc_k):
        return (self.supplier_gft(mc_k,P_js,j)**(1-self.beta))*((self.buyer_gft(j,P_js, mc_k))**self.beta)

# Example setup
gamma = 0.8
delta = 0.4
eta =  -1.5
beta = 0.0

Q_s = torch.tensor(10.0)
P_s = torch.tensor(5.0)
omega = torch.tensor(0.1)
P_L = torch.tensor(1.0)

model = Model(delta, gamma, beta, eta, Q_s, P_s, omega, P_L)

# Initialize variables

L = torch.tensor(3.0, requires_grad=True)

P_js = torch.tensor([2.0, 1.2, 0.9, 1.1])
mc_k = 0.9*P_js
n_inputs = len(P_js)
M_js = torch.ones(n_inputs, requires_grad=True)
def scipy_objective(x_np):
    x = torch.tensor(x_np, dtype=torch.double, requires_grad=True)
    x = torch.exp(x)
    L = x[0]
    M_js = x[1:]
    profit = model.objective(L, M_js, P_js)
    return -profit.item()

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

def optimize_price_j(model, P_js_tensor, j, mc_k):
    # Clone input tensor
    P_js = P_js_tensor.clone().detach()

    # Define bounds for scalar optimization (wrapped in list)
    bounds = [(mc_k.item(), 10.0)]

    # Initial guess: current value of P_js[j]
    x0 = [mc_k.item()+0.01]

    # Objective function for minimize (input is a 1D array)
    def objective(p_j_array):
        p_j_value = p_j_array[0]
        P_js_local = P_js.clone()
        P_js_local[j] = torch.tensor(p_j_value, dtype=torch.float32)

        value = model.bargaining(P_js_local, j, mc_k)
        return -value.item()  # negate for maximization


    # Run the optimizer
    result = minimize(objective, x0=x0, bounds=bounds, method='Powell')

    if result.success:
        print(result)
        optimal_price = result.x[0]
        max_value = -result.fun
        return optimal_price, max_value
    else:
        raise RuntimeError("Optimization failed: " + result.message)

j = 1

optimal_Pj, max_bargaining_val = optimize_price_j(model, P_js, j, mc_k[j])

print(f"Optimal P[{j}] = {optimal_Pj:.4f}")
print(f"Maximized bargaining value = {max_bargaining_val:.4f}")

for test_p in torch.linspace(mc_k[j] + 0.01, 5.0, steps=20):
    P_test = P_js.clone()
    P_test[j] = test_p
    print(f"P = {test_p:.2f} → Bargaining = {model.bargaining(P_test, j, mc_k[j]).item():.4f}")

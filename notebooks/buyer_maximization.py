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

        assert 0 < delta < 1, f"delta must be in (0, 1), got {delta}"
        assert 0 < gamma < 1, f"gamma must be in (0, 1), got {gamma}"
        assert 0 < beta < 1, f"beta must be in (0, 1), got {beta}"
        assert eta< -1 , f"eta must be smaller than -1, got {eta}"
        assert P_L> 0 , f"P_L must be greater than 0, got {P_L}"

        self.delta = delta
        self.gamma = gamma
        self.beta = beta
        self.eta = eta
        self.Q_s = Q_s
        self.P_s = P_s
        self.omega = omega
        self.P_L = P_L

    def composite_input(self, M_js):

        return (torch.sum(M_js**self.delta))**(1/self.delta)

    def output(self, L, M_js):

        M = self.composite_input(M_js)
        CES = L**self.gamma + M**self.gamma
        CES = CES**(1/self.gamma)

        return torch.exp(self.omega)*CES

    def price(self, L, M_js):

        q = self.output(L,M_js)

        return self.P_s * (q/self.Q_s)**(1/self.eta)

    def profit(self, L, M_js, P_js):

        q = self.output(L,M_js)
        p = self.price(L,M_js)

        return p*q - self.P_L*L-torch.sum(P_js*M_js)

    def objective(self, L, M_js, P_js):

        M = (torch.sum(M_js**self.delta))**(1/self.delta)
        q = torch.exp(self.omega)*((L**self.gamma + M**self.gamma)**(1/self.gamma))
        p = self.P_s * ((q/self.Q_s)**(1/self.eta))

        return p*q - self.P_L*L-torch.sum(P_js*M_js)

    def P_M(self, P_js):

        expo_inner = self.delta/(self.delta-1)

        return (torch.sum(P_js**expo_inner))**(1/expo_inner)

    def pjinput(self, P_js):

        expo = self.gamma/(self.gamma-1)

        return (self.P_L**expo + self.P_M(P_js)**expo)**(1/expo)


    def solution_Q(self,P_js): # correct

        scale = self.Q_s * torch.exp(-self.eta*self.omega) * (self.eta/(self.eta+1))**self.eta /(self.P_s)**self.eta

        return scale* self.pjinput(P_js)**self.eta

    def solution_l(self,P_js):

        return self.solution_Q(P_js)*torch.exp(-self.omega)*(self.P_L/self.pjinput(P_js))**(1/(self.gamma-1))

    def solution_m(self, P_js):
        l = self.solution_l(P_js)
        nume = P_js**(1/(self.delta-1))
        expo = self.delta/(self.delta-1)
        denom = ((torch.sum(P_js**expo))**(self.gamma/self.delta-1)) **(1/(self.gamma-1))
        denom = denom* self.P_L**(1/(self.gamma-1))
        return l*nume/denom
# Example setup
gamma = 0.8
delta = 0.4
eta =  -1.5
beta = 0.9
Q_s = torch.tensor(10.0)
P_s = torch.tensor(5.0)
omega = torch.tensor(0.1)
P_L = torch.tensor(1.0)

model = Model(delta, gamma, beta, eta, Q_s, P_s, omega, P_L)

# Initialize variables

L = torch.tensor(3.0, requires_grad=True)

P_js = torch.tensor([2.0, 1.2, 0.9, 1.1])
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

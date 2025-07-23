import numpy as np
from scipy.optimize import minimize

# Set fixed parameters
P_t = 1.0        # Aggregate price index
Q_t = 1.0        # Aggregate quantity index
omega = 0.3      # Productivity shock
alpha_L = 0.3
alpha_K = 0.4
alpha_m = 0.3
sigma = 0.8
delta = 0.9
K = 1.0          # Capital is fixed
P_L = 1.0        # Wage
P_m = np.array([1.0, 1.2])  # Prices of intermediate goods
eta = -4.0
# Number of intermediate inputs
n_m = len(P_m)

# Define production function Q_j
def Q_j_func(L, m_vec):
    term_L = alpha_L * (L ** sigma)
    term_K = alpha_K * (K ** sigma)
    term_m = alpha_m * (np.sum(m_vec ** delta) ** (sigma / delta))
    return np.exp(omega) * (term_L + term_K + term_m) ** (1 / sigma)

# Define price function P_j
def P_j_func(Q_j):
    return P_t * (Q_j ** (1 / eta)) / (Q_t ** (1 / eta))

# Objective function to maximize (negative for minimization)
def objective(x):
    L = x[0]
    m_vec = x[1:]
    Qj = Q_j_func(L, m_vec)
    Pj = P_j_func(Qj)
    revenue = np.sum(Pj * Qj)
    cost_L = P_L * L
    cost_m = np.sum(P_m * m_vec)
    return -(revenue - cost_L - cost_m)

# Initial guess: L and each m_j
x0 = np.array([1.0] + [0.5] * n_m)

# Bounds for L and m_j ≥ 0
bounds = [(1e-16, None)] * (1 + n_m)

# Run the optimizer
result = minimize(
    objective,
    x0,
    method='L-BFGS-B',
    bounds=bounds,
    options={
        'ftol': 1e-12,
        'gtol': 1e-12,
        'disp': True,
        'maxiter': 100000
    }
)

# Extract optimal values
L_opt = result.x[0]
m_opt = result.x[1:]
Q_opt = Q_j_func(L_opt, m_opt)
P_opt = P_j_func(Q_opt)

import pandas as pd


df = pd.DataFrame({
    "Variable": ["L"] + [f"m_{j+1}" for j in range(n_m)] + ["Q_j", "P_j"],
    "Value": [L_opt] + list(m_opt) + [Q_opt, P_opt]
})

print(df)
print(result)

from scipy.optimize import root_scalar
pm_power = P_m ** (delta / (delta - 1))
sum_pm_power = np.sum(pm_power)

# Define the function for the system of equations in terms of X
def system_equation(X):
    # Compute term_j for each intermediate good
    term_js = np.array([
        (alpha_L * P_m[j] ** ((sigma - 1) / (delta - 1)) /
         (alpha_m * (sum_pm_power) ** ((sigma / delta) - 1) * P_L)) ** (1 / (sigma - 1))
        for j in range(len(P_m))
    ])

    left = ((eta + 1) / eta) * (P_t / Q_t ** (1 / eta)) * (X ** (1 / eta))

    sum_term_cost = P_L + np.sum(P_m * term_js)
    term_power = (1 - (alpha_K * K ** sigma) * (X * np.exp(-omega)) ** (-sigma))**(1/sigma-1)
    denom = (alpha_L + alpha_m * (np.sum(term_js ** delta)) ** (sigma / delta)) ** (1 / sigma)

    right = np.exp(-omega) * sum_term_cost * term_power / denom

    return left - right

low = alpha_K**(1/sigma)*K*np.exp(omega)
# Solve for X
sol = root_scalar(system_equation, bracket=[low, 100], method='brentq')

X_sol = sol.root if sol.converged else None

# Compute corresponding term_j values at solution
term_js_final = np.array([
    (alpha_L * P_m[j] ** ((sigma - 1) / (delta - 1)) /
     (alpha_m * (sum_pm_power) ** (sigma / delta - 1) * P_L)) ** (1 / (sigma - 1))
    for j in range(len(P_m))
])

df_eq_sol = pd.DataFrame({
    "Variable": ["X"] + [f"term_{j+1}" for j in range(len(P_m))],
    "Value": [X_sol] + list(term_js_final)
})

print(df_eq_sol)

term_js = np.array([
        ((alpha_L * P_m[j] ** ((sigma - 1) / (delta - 1))) /
         (alpha_m * (sum_pm_power) ** ((sigma / delta) - 1) * P_L)) ** (1 / (sigma - 1))
        for j in range(len(P_m))
    ])
denom = (alpha_L + alpha_m * (np.sum(term_js ** delta)) ** (sigma / delta)) ** (1 / sigma)
num = ((X_sol * np.exp(-omega)) ** (sigma) - (alpha_K * K ** sigma) ) ** (1 / sigma)
print(num/denom)

# %%
# imports
import pickle
from pathlib import Path
import pymc as pm
import numpy as np
import arviz as az
import matplotlib.pyplot as plt
from firm_sim.steps import Model
import torch
import yaml
import pytensor.tensor as at
# %%
S = 3
J = 10
file_path = Path(f"outputs/bargaining_network_S{S}_J{J}.pkl")
if not file_path.exists():
    print(f"❌ File not found: {file_path}")

with file_path.open("rb") as f:
    data = pickle.load(f)


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return x

PM_full = np.stack([to_numpy(data[i]["P_M"]) for i in range(len(data))], axis=0)
M_full  = np.stack([to_numpy(data[i]["M"])   for i in range(len(data))], axis=0)
PL_full = np.stack([to_numpy(data[i]["P_L"]) for i in range(len(data))], axis=0)
L_full  = np.stack([to_numpy(data[i]["L"])   for i in range(len(data))], axis=0)
Y_full  = np.stack([to_numpy(data[i]["P_S"]).transpose(2, 0, 1) for i in range(len(data))], axis=0)
#W_true = np.stack([data[i]["Network"][:, :, :] for i in range(len(data))], axis=0)
N, B, T, P = PM_full.shape
N, P, K, T = Y_full.shape
n_buyers = B
n_sellers = K
print(type(PM_full))
def load_params(path="params.yaml", config_name="Multi_Material_Network"):
    with open(path, "r") as f:
        full_config = yaml.safe_load(f)
    raw = full_config[config_name]
    flat = {k: v for d in raw for k, v in d.items()}
    return flat

params= load_params()

# %%
# here N is number of simualtions
# B number of buyer firms,
# T is time priods
# P is products
# K is number of sellers
# What i observe if for every time periods the price a buyer b pays for a product p sold by seller s.
# The observed data is in X_full
# the equation that that i derived from my models is this for pricing
#


# ==== Constants ====
delta = params['delta']
gamma = (params['sigma'] - 1)/params['sigma']
eta = params['eta']
outer_expo = gamma / (gamma - 1)
inner_expo = delta / (delta - 1)

# ==== Structural Functions ====
def pjinput(P_Lj, P_js):
    P_M = np.sum(P_js ** inner_expo) ** (1 / inner_expo)
    return (P_Lj ** outer_expo + P_M ** outer_expo) ** (1 / outer_expo)

def share_inter(P_Lj, P_js):
    P_M = np.sum(P_js ** inner_expo) ** (1 / inner_expo)
    pj_in = pjinput(P_Lj, P_js)
    return (P_M / pj_in) ** outer_expo

def share_input(P_js, j):
    return (P_js[j] ** inner_expo) / np.sum(P_js ** inner_expo)

def epsilon(share_inter_j, share_input_jp):
    return (
        - (eta - 1 / (gamma - 1)) * share_inter_j * share_input_jp
        - 1 / (delta - 1)
        + (gamma - delta) / ((gamma - 1) * (delta - 1)) * share_input_jp
    )

def theta(beta, P_Lj, P_js, j, share_inter_j, share_input_jp):
    Pj_in = pjinput(P_Lj, P_js)
    profit = Pj_in ** (eta + 1)
    outside_P = P_js.copy()
    outside_P[j] = outside_P[j] * 1.2
    outside_profit = pjinput(P_Lj, outside_P) ** (eta + 1)
    return (beta / (beta - 1)) * (1 + eta) * profit * share_inter_j * share_input_jp / (profit - outside_profit)

# ==== Data (Simulation n=0) ====
PM = PM_full[0]   # shape: (B, T, P)
PL = PL_full[0]   # shape: (B, T)
M = M_full[0]     # shape: (B, T, P)

B, T, P = PM.shape
B = 5
P = 3
T = 5
PM = PM_full[0][:B, :T, :P]
PL = PL_full[0][:B, :T]
M  = M_full[0][:B, :T, :P]

print(B,T,P)
# ==== PyMC Model ====
with pm.Model() as model:

    # Prior over beta for each buyer-product
    beta = pm.Uniform("beta", lower=0.01, upper=0.99, shape=(B, P))

    # Prior over sigma
    sigma = pm.HalfNormal("sigma", sigma=0.2)

    # Likelihood
    for b in range(B):
        for p in range(P):
            price_model_btps = []
            price_obs_btps = []

            for t in range(T):
                P_Lbt = PL[b, t]
                P_js = PM[b, t, :]  # vector of prices for all products at time t
                share_inter_j = share_inter(P_Lbt, P_js)
                share_input_jp = share_input(P_js, p)
                eps = epsilon(share_inter_j, share_input_jp)
                th = theta(beta[b, p], P_Lbt, P_js, p, share_inter_j, share_input_jp)
                price_model = (th + eps - 1) / (th + eps)
                price_model_btps.append(price_model)
                price_obs_btps.append(PM[b, t, p])

            price_model_btps = at.stack(price_model_btps)
            price_obs_btps = at.as_tensor_variable(np.array(price_obs_btps, dtype=np.float64))

            # ✅ Use at.log (symbolic log)
            pm.Lognormal(
                f"logprice_b{b}_p{p}",
                mu=at.log(price_model_btps),
                sigma=sigma,
                observed=price_obs_btps
            )

    trace = pm.sample(1000, tune=1000, target_accept=0.9, return_inferencedata=True)

# Plotting posteriors of beta
az.plot_posterior(trace, var_names=["beta"])
plt.show()

# Mean estimates
beta_mean = trace.posterior['beta'].mean(dim=("chain", "draw")).values
print("Posterior mean of beta:", beta_mean.shape)

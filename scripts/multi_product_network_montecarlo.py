# %%
import yaml
import pickle
import os
from firm_sim.simulation import MultiProductNetworkSimulations

# %%
def load_params(path="params.yaml", config_name="Multi_Material_Network"):
    with open(path, "r") as f:
        full_config = yaml.safe_load(f)

    # Flatten list of dicts to a single dict
    raw = full_config[config_name]
    flat = {k: v for d in raw for k, v in d.items()}
    return flat

# %%
params_dict = load_params()
N = params_dict['N']
all_outputs = []

for i in range(N):
    sim = MultiProductNetworkSimulations(params_dict=params_dict, seed=42 + i)
    R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M, network, P_S = sim.run()

    output = {
        "R": R,
        "Q": Q,
        "M": M,
        "L": L,
        "P": P,
        "omega_B": omega_B,
        "omega_S": omega_S,
        "I": I,
        "K": K,
        "P_L": P_L,
        "P_M": P_M,
        "Network": network,
        "P_S": P_S
    }
    all_outputs.append(output)

# Save the list of outputs into a single .pkl file
os.makedirs("outputs", exist_ok=True)
with open("outputs/bargaining_network_outputs_all.pkl", "wb") as f:
    pickle.dump(all_outputs, f)

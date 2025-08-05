import yaml
import pickle
import os
from firm_sim.simulation import MultiProductNetworkSimulations

# Toggle this to True to run just the default setup
USE_DEFAULT = False  # ⇦ set this to False to run all combinations

def load_params(path="params.yaml", config_name="Multi_Material_Network"):
    with open(path, "r") as f:
        full_config = yaml.safe_load(f)
    raw = full_config[config_name]
    flat = {k: v for d in raw for k, v in d.items()}
    return flat

def run_simulations(params_dict, S_val, J_val):
    print(f"🔁 Running simulations for S={S_val}, J={J_val}")

    params_dict['S'] = S_val
    params_dict['J'] = J_val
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

    os.makedirs("outputs", exist_ok=True)
    filename = f"outputs/bargaining_network_S{S_val}_J{J_val}.pkl"
    with open(filename, "wb") as f:
        pickle.dump(all_outputs, f)

    print(f"✅ Saved results to {filename}")


# ========================
# 🔁 Run simulations here
# ========================
params_dict = load_params()

if USE_DEFAULT:
    print(f"Running Simulations for S={S_val} and J={J_val}")
    run_simulations(params_dict, S_val=10, J_val=100)
else:
    s_j_pairs = [
        (3, 3), (3, 10), (3, 20), (3, 100),
        (10, 3), (10, 10), (10, 20), (10, 50), (10, 100),
        (100, 3), (100, 10), (100, 100), (100, 200),
    ]
    for S_val, J_val in s_j_pairs:
        print(f"Running Simulations for S={S_val} and J={J_val}")
        run_simulations(params_dict.copy(), S_val, J_val)

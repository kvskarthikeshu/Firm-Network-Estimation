import pickle
import pandas as pd
import matplotlib.pyplot as plt
import os
from functools import reduce
#import ace_tools as tools
# Load the pickle file
with open("outputs/bargaining_outputs_all.pkl", "rb") as f:
    all_outputs = pickle.load(f)

# Process the first simulation output (N = 1)
def to_long_df(data_dict):
    dfs = []
    for varname, arr in data_dict.items():
        if isinstance(arr, (list, tuple)):
            arr = np.array(arr)
        if arr.ndim == 2:  # (J, T)
            df = pd.DataFrame(arr)
            df = df.reset_index().melt(id_vars='index', var_name='time', value_name=varname)
            df = df.rename(columns={'index': 'firm'})
        elif arr.ndim == 1:  # (T,)
            df = pd.DataFrame({varname: arr})
            df = df.reset_index().rename(columns={'index': 'time'})
            df['firm'] = 0  # broadcast for compatibility
        else:
            continue  # Skip scalars or unexpected shapes
        dfs.append(df)

    # Merge all DataFrames on ['firm', 'time']
    merged_df = reduce(lambda left, right: pd.merge(left, right, on=['firm', 'time'], how='outer'), dfs)
    return merged_df

# Convert to long DataFrame
df = to_long_df(all_outputs[0])

# Plot each variable over time for firm 0
firm_id = 0
firm_df = df[df['firm'] == firm_id]

# Plot and save figures
os.makedirs("outputs/plots", exist_ok=True)
for col in df.columns:
    if col not in ['firm', 'time']:
        plt.figure()
        plt.plot(firm_df['time'], firm_df[col])
        plt.title(f"{col} over time for firm {firm_id}")
        plt.xlabel("Time")
        plt.ylabel(col)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"outputs/plots/{col}_firm{firm_id}.png")
        plt.close()


#tools.display_dataframe_to_user(name="Firm Time Series Data", dataframe=firm_df)

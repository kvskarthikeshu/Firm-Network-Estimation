# %%
# imports
import pickle
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import logging
from datetime import datetime

# %%
# logging
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

# Now configure logging again
today = datetime.now().strftime("%Y-%m-%d")
log_file = f"logs/simulation_{today}.log"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode='a'),
        logging.StreamHandler()
    ]
)



# Reproducibility
torch.manual_seed(0)
np.random.seed(0)

# %%
# Load the data
file_path = Path("outputs/bargaining_network_outputs_all.pkl")
with file_path.open("rb") as f:
    data = pickle.load(f)

# %%
i = 0
data[i]["P_S"].shape
# %%

X_full = data[i]["P_M"][:,:,0]  # (N, K, T)
Y_full = data[i]["P_S"][0,:,:]  # (N, K, T)
Y_full = Y_full.T
W_true = data[i]["Network"][0,:,:]
B, T = X_full.shape
K,T = Y_full.shape
n_buyers = B
n_sellers = K
N = 1




# %%
class HardSigmoid(nn.Module):
    def forward(self, x):
            return torch.clamp(x/6  + 0.5, min=0.0, max=1.0)

# Define the network
class BuyerSellerNet(nn.Module):
    def __init__(self, n_buyers, n_sellers, mask, dropout_p=0.0):
        super().__init__()
        self.n_buyers = n_buyers
        self.n_sellers = n_sellers
        self.mask = mask.int()
        self.final_dim = mask.int().sum()
        self.mask_indices = self.mask.flatten().nonzero(as_tuple=False).squeeze(1)
        self.fwd = nn.Sequential(
            nn.Linear(n_buyers+n_sellers, 32, bias=False),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(32, 32, bias=False),
            nn.Tanh(),
            nn.Dropout(dropout_p),
            nn.Linear(32, self.final_dim, bias=False),
            HardSigmoid()
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
            batch_size = x.shape[0]

            # Predict only for valid entries
            W_flat = self.fwd(x)  # shape: (batch_size, final_dim)

            # Initialize full zero matrix
            W_full = torch.zeros(batch_size, self.n_sellers * self.n_buyers, device=x.device)

            # Scatter the learned values into valid positions
            W_full[:, self.mask_indices] = W_flat

            # Reshape into full matrix
            W = W_full.view(batch_size, self.n_sellers, self.n_buyers)

            # Row normalization
            W_sum = W.sum(dim=2, keepdim=True) + 1e-16
            W = W / W_sum

            return W, W_flat




def iteraive_run(X_n, Y_n, mask, iter):
    T = X_n.shape[0]
    dataset = TensorDataset(X_n, Y_n)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = BuyerSellerNet(n_buyers, n_sellers, mask)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.001)
    criterion = nn.MSELoss(reduction="sum")

    best_loss = float("inf")
    best_W = None

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        pos = min(T-1,epoch % 15)
        input = torch.cat([X_n[pos], Y_n[pos]]).unsqueeze(0)

        for xb, yb in loader:
            W, _ = model(input)
            mask_gate = torch.sigmoid(100 * (W - 0.05))  # sharp transition
            W = W * mask_gate
            xb = xb.unsqueeze(2)
            W_expanded = W.expand(xb.shape[0], -1, -1)  # shape: (batch_size, n_sellers, n_buyers)
            y_pred = torch.bmm(W_expanded, xb).squeeze(2)
            loss = criterion(y_pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        if running_loss < best_loss:
            best_loss = running_loss
            WW = torch.zeros(mask.int().sum())
            W_pred_flat = torch.zeros((n_sellers, n_buyers))
            with torch.no_grad():
                for i in range(T):
                    input = torch.cat([X_n[i], Y_n[i]]).unsqueeze(0)
                    W_pred, W_flat = model(input)  # (1, K*K)
                    W_pred_flat =W_pred_flat+ W_pred/T
                    WW = WW + W_flat/T
                best_W = W_pred_flat.view(n_sellers, n_buyers)

    mask = best_W>1e-3*iter

    return best_W, mask

# Training configuration
lr = 0.002
epochs = 100
batch_size = 2
log_every = 5000

W_all = []
metrics_all = []
l1_lambda = 0.01
l2_lambda = 0.1
print(f"Loaded {N} simulations; each has {K} sellers and {B} buyers, over {T} periods.")
logging.info("--- Itertive ---\n")
logging.info("===== Simulation Configuration =====")
logging.info(f"Number of simulations      : {N}")
logging.info(f"Number of buyers (n_buyers): {n_buyers}")
logging.info(f"Number of sellers (n_sellers): {n_sellers}")
logging.info(f"Time periods (T)           : {T}")
logging.info(f"Batch size                 : {batch_size}")
logging.info(f"Learning rate              : {lr}")
logging.info(f"Epochs                     : {epochs}")
logging.info(f"Weight decay (L2)          : 0.001")
logging.info(f"L1 regularization lambda   : {l1_lambda}")
logging.info(f"L2 regularization lambda   : {l2_lambda}")
logging.info(f"Dropout                    : included in model (p=0.0)")  # Update if you change p
logging.info(f"HardSigmoid formula        : clamp(x / 6 + 0.5, 0, 1)")
logging.info(f"Prediction threshold       : > {(1/n_buyers)*1.8:.3f}")
logging.info(f"Softmax                    : False")
logging.info("====================================\n")
for n in range(10):
    X_n = X_full[n].T  # shape: (T, B)
    Y_n = Y_full[n].T  # shape: (T, K)
    mask = torch.ones(n_sellers, n_buyers)
    length = n_sellers*n_buyers
    for i in range(40):
        best_W, mask = iteraive_run(X_n, Y_n, mask, i)
        if length - len(mask.int().flatten().nonzero(as_tuple=False).squeeze(1)) == 0:
            break
        lenght = len(mask.int().flatten().nonzero(as_tuple=False).squeeze(1))
    W_all.append(best_W)
    pred_bin = best_W > (1/n_buyers)*1.8

    true_bin = W_true>0.0

    tp = torch.sum((pred_bin == 1) & (true_bin == 1)).item()
    tn = torch.sum((pred_bin == 0) & (true_bin == 0)).item()
    fp = torch.sum((pred_bin == 1) & (true_bin == 0)).item()
    fn = torch.sum((pred_bin == 0) & (true_bin == 1)).item()
    total = K * B

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")

    metrics_all.append({"acc": accuracy, "prec": precision, "rec": recall, "f1": f1})

    logging.info(f"[Sim {n:02d}], N = {torch.sum(pred_bin)} Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")

# Summary across all simulations
accs = torch.tensor([m["acc"] for m in metrics_all])
precs = torch.tensor([m["prec"] for m in metrics_all])
recs = torch.tensor([m["rec"] for m in metrics_all])
f1s = torch.tensor([m["f1"] for m in metrics_all])

def nanmeanstd(tensor):
    mask = ~torch.isnan(tensor)
    valid = tensor[mask]
    return valid.mean(), valid.std()

acc_mean, acc_std = nanmeanstd(accs)
prec_mean, prec_std = nanmeanstd(precs)
rec_mean, rec_std = nanmeanstd(recs)
f1_mean, f1_std = nanmeanstd(f1s)

logging.info("\n--- Classification summary over all simulations ---")
logging.info(f"Accuracy : mean={acc_mean:.3f}, std={acc_std:.3f}")
logging.info(f"Precision: mean={prec_mean:.3f}, std={prec_std:.3f}")
logging.info(f"Recall   : mean={rec_mean:.3f}, std={rec_std:.3f}")
logging.info(f"F1 score : mean={f1_mean:.3f}, std={f1_std:.3f} \n\n\n\n")


# %%
W_true
# %%
W_all
# %%
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt

#best_W = torch.clamp(best_W/0.6, min=0.0, max =1.0)
probs = (best_W).flatten().numpy()
truth = (W_true >0.0).int().flatten().numpy()

# Compute calibration curve
temperatures = [0.2,1.0]

plt.figure(figsize=(7, 6))
for T in temperatures:
    scaled_W = torch.clamp(best_W / T, 0, 1)
    probs = (scaled_W).flatten().numpy()
    prob_true, prob_pred = calibration_curve(truth, probs, n_bins=50)
    plt.plot(prob_pred, prob_true, marker='o', label=f'T={T:.2f}')

plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect Calibration')
plt.xlabel("Predicted probability")
plt.ylabel("True frequency")
plt.title("Calibration Curves for Various T")
plt.legend()
plt.grid(True)
plt.show()




    # Evaluate best_W after training

    #print(torch.round(best_W, decimals=3))

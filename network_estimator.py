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
from tqdm import tqdm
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
        #logging.StreamHandler()
    ]
)



# Reproducibility
torch.manual_seed(43)
np.random.seed(43)

# %%
# Define S_J pairs
USE_DEFAULT = True

default_pair = (10, 100)

s_j_pairs = [
    (3, 3), (3, 10), (3, 20), (3, 100),
    (10, 3), (10, 10), (10, 20), (10, 50), (10, 100),
    (100, 3), (100, 10), (100, 100), (100, 200),
]

# %%
# define the model
class HardSigmoid(nn.Module):
    def forward(self, x):
            return torch.clamp(x/6  + 0.5, min=0.0, max=1.0)

# Define the network
class BuyerSellerNet(nn.Module):
    def __init__(self, n_buyers, n_sellers,n_hidden=32, dropout_p=0.0):
        super().__init__()
        self.n_buyers = n_buyers
        self.n_sellers = n_sellers
        self.Weights = torch.ones(n_sellers, n_buyers)
        self.fwd = nn.Sequential(
            nn.Linear(n_buyers+n_sellers, n_hidden, bias=False),
            nn.Tanh(),
            nn.Linear(n_hidden, n_hidden, bias=False),
            nn.Tanh(),
            nn.Linear(n_hidden, n_hidden, bias=False),
            nn.Tanh(),
            nn.Linear(n_hidden, n_hidden, bias=False),
            nn.Tanh(),
            nn.Linear(n_hidden, n_sellers * n_buyers, bias=False),
            nn.Sigmoid()#HardSigmoid()
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        batch_size = x.shape[0]
        W_flat = self.fwd(x)  # shape: (batch_size, n_sellers + n_buyers)
        W = W_flat.view(batch_size, self.n_sellers, self.n_buyers)
        Weights = self.Weights.expand(batch_size, -1, -1)
        W = W*Weights
        # Row normalization
        W_sum = W.sum(dim=2, keepdim=True) + 1e-16
        W = W / W_sum
        return  W, W_sum, W*W_sum


def train_single_sim(n, X_n, Y_n, W_true_n, model_config):
    model = BuyerSellerNet(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss(reduction="sum")

    best_loss = float("inf")
    best_W = None

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        pos = min(T - 1, epoch % 8)
        input = torch.cat([X_n[pos], Y_n[pos]]).unsqueeze(0)

        for t in range(T):
            xb = X_n[t].unsqueeze(0).unsqueeze(2)  # (1, B, 1)
            yb = Y_n[t].unsqueeze(0)               # (1, K)
            W, _, _ = model(input)
            W_exp = W.expand(xb.shape[0], -1, -1)
            y_pred = torch.bmm(W_exp, xb).squeeze(2)
            loss = criterion(y_pred, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        if running_loss < best_loss:
            best_loss = running_loss
            W_pred_flat = torch.zeros((n_sellers, n_buyers))
            with torch.no_grad():
                for i in range(T):
                    input = torch.cat([X_n[i], Y_n[i]]).unsqueeze(0)
                    _, _, W_full = model(input)
                    for j in range(n_sellers):
                        if Y_n[i][j] == 0.0:
                            W_full[:, j, :] = 0.0
                    W_pred_flat += W_full / T
            best_W = W_pred_flat.view(n_sellers, n_buyers)

    pred_bin = best_W > threshold
    true_bin = W_true_n > 0.0

    tp = torch.sum((pred_bin == 1) & (true_bin == 1)).item()
    tn = torch.sum((pred_bin == 0) & (true_bin == 0)).item()
    fp = torch.sum((pred_bin == 1) & (true_bin == 0)).item()
    fn = torch.sum((pred_bin == 0) & (true_bin == 1)).item()
    total = true_bin.numel()

    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")

    return best_W, {"acc": accuracy, "prec": precision, "rec": recall, "f1": f1}



def train_on_pair(S, J):

    print(f"🔁 Running Estimations for S={S}, J={J}")
    file_path = Path(f"outputs/bargaining_network_S{S}_J{J}.pkl")
    if not file_path.exists():
        print(f"❌ File not found: {file_path}")
        return

    with file_path.open("rb") as f:
        data = pickle.load(f)

    i = 0
    X_full = torch.stack([data[i]["P_M"][:, :, 0] for i in range(len(data))], dim=0)
    Y_full = torch.stack([data[i]["P_S"][0, :, :].T for i in range(len(data))], dim=0)
    W_true = torch.stack([data[i]["Network"][0, :, :] for i in range(len(data))], dim=0)
    N, B, T = X_full.shape
    N, K, T = Y_full.shape
    n_buyers = B
    n_sellers = K


    lr = 0.001
    epochs = 1000
    batch_size = 1
    log_every = 5000
    weight_decay = 0.00
    W_all = []
    metrics_all = []
    threshold = 0.1
    logging.info("===== Simulation Configuration =====")
    logging.info(f"Number of simulations      : {N}")
    logging.info(f"Number of buyers (n_buyers): {n_buyers}")
    logging.info(f"Number of sellers (n_sellers): {n_sellers}")
    logging.info(f"Time periods (T)           : {T}")
    logging.info(f"Total Links                : {n_buyers}          ")
    logging.info(f"Batch size                 : {batch_size}")
    logging.info(f"Learning rate              : {lr}")
    logging.info(f"Epochs                     : {epochs}")
    logging.info(f"Weight decay (L2)          : {weight_decay}")
    logging.info(f"HardSigmoid formula        : clamp(x / 6 + 0.5, 0, 1)")
    logging.info(f"Prediction threshold       : > {threshold:.3f}")
    model_log = BuyerSellerNet(n_buyers, n_sellers)
    logging.info(f"Model architecture:        : {model_log}" )
    logging.info("====================================\n")



    for n in tqdm(range(N), desc=f"Training sims S={S}, J={J}", ncols=100):
        X_n = X_full[n].T  # shape: (T, B)
        Y_n = Y_full[n].T  # shape: (T, K)

        dataset = TensorDataset(X_n, Y_n)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        model = BuyerSellerNet(n_buyers, n_sellers)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss(reduction="sum")

        best_loss = float("inf")
        best_W = None

        for epoch in range(1, epochs + 1):
            running_loss = 0.0
            pos = min(T-1,epoch % 8)

            input = torch.cat([X_n[pos], Y_n[pos]]).unsqueeze(0)

            for xb, yb in loader:
                W,_,_ = model(input)
                xb = xb.unsqueeze(2)
                W_expanded = W.expand(xb.shape[0], -1, -1)  # shape: (batch_size, n_sellers, n_buyers)
                y_pred = torch.bmm(W_expanded, xb).squeeze(2)
                loss = criterion(y_pred, yb) #+ l1_lambda * entropy
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            if running_loss < best_loss:
                best_loss = running_loss
                W_pred_flat = torch.zeros((n_sellers, n_buyers))
                with torch.no_grad():
                    for i in range(T):
                        input = torch.cat([X_n[i], Y_n[i]]).unsqueeze(0)
                        W_pred, W_sum,_ = model(input)  # (1, K*K)
                        for j in range(n_sellers):
                            if Y_n[i][j] == 0.0:
                                _[:,j,:] = 0.0
                        W_pred_flat =W_pred_flat+ _/T
                    best_W = W_pred_flat.view(n_sellers, n_buyers)


        # Evaluate best_W after training
        W_all.append(best_W)

        pred_bin = best_W>threshold

        true_bin = W_true[n]>0.0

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

        #print(f"[Sim {n:02d}], N = {torch.sum(pred_bin)} Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
        #print(torch.round(best_W, decimals=3))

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


if USE_DEFAULT:
    S, J = default_pair
    train_on_pair(S, J)
else:
    for S, J in s_j_pairs:
        train_on_pair(S, J)













# %%
"""
W_sum
# %%
A = W_true[-1]
A.sum(dim=1)
# %%
print(Y_full[-1], X_full[-1])
# %%
W_all[-1], W_true[-1]
# %%
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
#best_W = torch.clamp(best_W/0.6, min=0.0, max =1.0)
probs = (best_W).flatten().numpy()
truth = (W_true[-1] >0.0).int().flatten().numpy()
# Compute calibration curve
temperatures = [1.0]
plt.figure(figsize=(7, 6))
for T in temperatures:
    scaled_W = torch.clamp(best_W / T, 0, 1)
    probs = (scaled_W>threshold).flatten().numpy()
    prob_true, prob_pred = calibration_curve(truth, probs, n_bins=100)
    plt.plot(prob_pred, prob_true, marker='o', label=f'T={T:.2f}')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect Calibration')
plt.xlabel("Predicted probability")
plt.ylabel("True frequency")
plt.title("Calibration Curves for Various T")
plt.legend()
plt.grid(True)
plt.show()
"""

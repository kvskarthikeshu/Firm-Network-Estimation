# %%
# imports

import numpy as np
import torch
from torch import nn


# Reproducibility
torch.manual_seed(42)
np.random.seed(42)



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

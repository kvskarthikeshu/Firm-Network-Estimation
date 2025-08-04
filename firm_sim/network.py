import networkx as nx
import numpy as np


def random_nonnegative_sum(N, K, seed=None):
    rng = np.random.default_rng(seed)

    # Choose N-1 divider positions from K+N-1 total slots
    dividers = rng.choice(range(K + N - 1), size=N - 1, replace=False)
    dividers = np.sort(dividers)

    # Insert dummy dividers at start and end
    positions = [-1] + dividers.tolist() + [K + N - 1]

    # Compute the number of stars between dividers
    parts = [positions[i+1] - positions[i] - 1 for i in range(N)]

    return parts


def buyer_supplier_network(p, B, S, seed):

    aseq = [1 for i in range(B)]
    bseq = random_nonnegative_sum(S,B, seed=seed*p)
    G = nx.bipartite.configuration_model(aseq=aseq, bseq=bseq, seed=seed)
    adjacency = nx.to_numpy_array(G)

    return adjacency[-S:,:B]

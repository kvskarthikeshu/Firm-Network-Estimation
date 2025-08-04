# %%
# imports

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt


# make the network

G = nx.petersen_graph()
subax1 = plt.subplot(121)
nx.draw(G, with_labels=True, font_weight='bold')
subax2 = plt.subplot(122)
nx.draw_shell(G, nlist=[range(5, 10), range(5)], with_labels=True, font_weight='bold')
# %%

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

B = 100
S = 11
aseq = [1 for i in range(B)]
bseq = random_nonnegative_sum(S,B)
print(bseq)
G = nx.bipartite.configuration_model(aseq=aseq, bseq=bseq)
nx.draw(G)
# %%
adjacency = nx.to_numpy_array(G)
adjacency.shape
print(adjacency[-S:,:B])

# %%
#

# Example sizes
P, S, J = 2, 3, 4
A = np.random.rand(P, S)         # shape (P, S)
B = np.zeros((P,S,J))
for p in range(P):
    aseq = [1 for i in range(J)]
    bseq = random_nonnegative_sum(S,J, seed=p)
    G = nx.bipartite.configuration_model(aseq=aseq, bseq=bseq, seed=p)   # shape (P, S, J)
    adjacency = nx.to_numpy_array(G)
    B[p,:,:] = adjacency[-S:,:J]


C = A[:, :, None] * B            # broadcast A to (P, S, 1), multiply with B

buyer_index = 2  # for example
C_j = C[:, :, buyer_index]  # shape (P, S)
print(A)

# %%
print(B[:,:,:])

# %%
print(np.einsum('ps,ps->p', A, B[:,:,3]))
# %%
#
Spending = np.random.rand(J,2, P)
print(Spending)

Spending[1,:].shape, B[:,:,1].shape, Spending[:,0,1]*B[1,:,:], Spending[:,1,1]*B[1,:,:]
# %%

sale = np.zeros((P,S, 2))

for p in range(P):
    for t in range(2):
        sale[p,:, t] = np.sum(Spending[:,t,p]*B[p,:,:], axis=1)
print(sale)
# %%
print(np.einsum('itp,psi->pts', Spending, B))

# E1 - The model of Monti et al. cannot see the size of a spread.
# A cascade G and k copies of G give the same output with mean pooling, not with sum pooling.
import torch
from torch_geometric.nn import GATConv

torch.manual_seed(0)

# A small cascade: 5 tweets, edges in both directions (undirected graph)
x = torch.randn(5, 8)
edges = torch.tensor([[0, 1], [0, 2], [2, 3], [2, 4]]).T
edges = torch.cat([edges, edges.flip(0)], dim=1)

def copies(x, edges, k):
    """k disjoint copies of the same cascade."""
    n = x.size(0)
    return x.repeat(k, 1), torch.cat([edges + i * n for i in range(k)], dim=1)

# Two GAT layers, as in the paper (random weights, no training)
conv1, conv2 = GATConv(8, 64), GATConv(64, 64)
def embed(x, edges):
    h = torch.selu(conv1(x, edges))
    return torch.selu(conv2(h, edges))

h1 = embed(x, edges)
print(" k   mean pooling   sum pooling")
for k in [1, 2, 10, 50]:
    hk = embed(*copies(x, edges, k))
    d_mean = (hk.mean(0) - h1.mean(0)).norm().item()
    d_sum = (hk.sum(0) - h1.sum(0)).norm().item()
    print(f"{k:>2}   {d_mean:12.1e}   {d_sum:11.1f}")

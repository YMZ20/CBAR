
from  torch import nn
import numpy as np
import matplotlib.pyplot as plt

import torch

def group_sparse(X, k, dim=1):
    m, n, _ = X.shape
    X_sum = X.clone()
    if dim == 1:
        for i in range(1, k+1):
            X_k = torch.zeros_like(X)
            X_k[:m-i, :, :] = X[i:, :, :]
            X_sum = X_sum + X_k
    elif dim == 2:
        for i in range(1, k+1):
            X_k = torch.zeros_like(X)
            X_k[:, :n-i, :] = X[:, i:, :]
            X_sum = X_sum + X_k
    return torch.norm(X_sum, p=1)

def normalize(data):
    m, n, p = data.shape

    normalized_data = np.zeros_like(data)

    for i in range(p):
        slice_data = data[:, :, i]

        max_val = np.max(slice_data)
        min_val = np.min(slice_data)

        normalized_slice = (slice_data - min_val) / (max_val - min_val)

        normalized_data[:, :, i] = normalized_slice

    return normalized_data

def hsi_show(X,band,title):
    plt.imshow(np.clip(np.stack((X[:, :, band[0]].cpu().detach().numpy(),
                                 X[:, :, band[1]].cpu().detach().numpy(),
                                 X[:, :, band[2]].cpu().detach().numpy()), 2), 0, 1))
    plt.title(title)
    plt.axis('off')
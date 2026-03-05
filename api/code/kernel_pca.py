from scipy.linalg import eigh
import numpy as np


def kernel_pca(K, n_components):
    N = K.shape[0]
    one_n = np.ones((N, N)) / N
    K = K - one_n.dot(K) - K.dot(one_n) + one_n.dot(K).dot(one_n)
    _, eigvecs = eigh(K)
    X_pc = np.column_stack([eigvecs[:, -i] for i in range(1, n_components+1)])
    return X_pc

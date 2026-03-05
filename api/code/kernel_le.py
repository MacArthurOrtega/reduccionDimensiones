import numpy as np

from api.code.kernel_pca import kernel_pca


def kle(data, num_dim, only_kenel=False):
    """
    Kernel LE
    """
    sigma = 50
    # N: data size
    N = len(data)
    # Distance matrix
    W, D = distance_matrix_preallocated_memory(data, N, sigma)
    L = np.subtract(D, W)
    K = np.linalg.pinv(L)
    K = np.dot(0.5, (K + K.T))
    if (only_kenel):
        return K
    else:
        # PCA is applied to the kernel matrix
        pca_data = kernel_pca(K, num_dim)
        return pca_data


def distance_matrix_preallocated_memory(data, N, sigma):

    W = np.zeros((N, N))
    D = np.copy(W)
    for i in range(N):
        W[i, :] = np.exp((-((data-data[i])**2).sum(axis=1))/(sigma*sigma))
        D[i][i] = sum(W[i, :])
    return W, D

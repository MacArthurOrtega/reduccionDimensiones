import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

from api.code.kernel_pca import kernel_pca


def kcmds(data, num_dim, only_kenel=False):
    """
    Kernel CMDS
    """
    # N: data size
    N = len(data)
    # Distance matrix
    D = euclidean_distances(data, squared=True)
    # Scaling to find the dot product matrix
    k = pow(N, -0.5)
    # Dot product matrix
    N1 = np.ones((N, 1)) * k
    # Identity matrix
    I = np.identity(N)
    # Identity matrix, temporary
    Itmp = I - (np.dot(N1, N1.T))
    K = np.dot(np.dot(np.dot(Itmp, -0.5), D), Itmp)
    if (only_kenel):
        return K
    else:
        # PCA is applied to the kernel matrix
        pca_data = kernel_pca(K, num_dim)
        return pca_data

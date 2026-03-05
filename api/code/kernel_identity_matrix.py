import numpy as np
from api.code.kernel_pca import kernel_pca


def identity_matriz(data, num_dim, only_kenel=False):
    # 🚩Necesita validar la logica
    """
    Kernel Identity Matrix
    """
    # N: tamaño de los datos
    N = len(data)
    K = np.identity(N)
    if (only_kenel):
        return K
    else:
        # Se crea el model PCA
        pca_data = kernel_pca(K, num_dim)
        return pca_data

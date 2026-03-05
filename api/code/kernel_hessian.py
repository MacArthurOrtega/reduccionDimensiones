from sklearn.manifold import LocallyLinearEmbedding


def khessian(data, num_dim):
    """
    Kernel HESSIAN
    """
    """"
    hessian: use the Hessian eigenmap method. 
    This method requires n_neighbors > n_components * (1 + (n_components + 1) / 2.
    """
    embedding = LocallyLinearEmbedding(
        n_components=num_dim,
        n_neighbors=10,
        eigen_solver='auto',
        method='hessian'
    )
    K = embedding.fit_transform(data)
    return K

from sklearn.manifold import LocallyLinearEmbedding


def kmodified(data, num_dim):
    """
    Kernel Modified Locally Linear Embedding
    """
    embedding = LocallyLinearEmbedding(
        n_components=num_dim,
        eigen_solver='auto',
        method='modified'
    )
    K = embedding.fit_transform(data)
    return K

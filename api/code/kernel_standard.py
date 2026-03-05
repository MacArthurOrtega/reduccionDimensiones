from sklearn.manifold import LocallyLinearEmbedding


def kstandard(data, num_dim):
    """
    Kernel LLE standard
    """
    embedding = LocallyLinearEmbedding(
        n_components=num_dim,  eigen_solver='auto', method='standard')
    K = embedding.fit_transform(data)
    return K

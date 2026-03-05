from sklearn.manifold import LocallyLinearEmbedding

def kltsa(data, num_dim):
    """
    Kernel LTSA
    """
    embedding = LocallyLinearEmbedding(n_components=num_dim,  eigen_solver='auto', method='ltsa')
    K = embedding.fit_transform(data)
    return K


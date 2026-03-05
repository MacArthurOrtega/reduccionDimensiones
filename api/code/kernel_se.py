from sklearn.manifold import SpectralEmbedding

def kse(data, num_dim):
    """
    Kernel Spectral Embedding
    """
    embedding = SpectralEmbedding(n_components=num_dim, n_neighbors=10)
    K = embedding.fit_transform(data)
    return K


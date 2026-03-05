from sklearn.manifold import Isomap

def kisomap(data, num_dim):
    """
    Kernel ISOMAP
    """
    embedding = Isomap(n_components=num_dim)
    K = embedding.fit_transform(data)
    return K


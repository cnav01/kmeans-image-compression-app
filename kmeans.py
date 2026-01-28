import numpy as np

def initialize_centroids(X, K):
    """
    Randomly initialize K centroids from the dataset X.
    
    param X: Input data points (numpy array)
    param K: Number of centroids to initialize
    return: Initialized centroids (numpy array) - shape (K, n_features)
    """
    idx = np.random.choice(len(X), K, replace=False)
    return X[idx]

def assign_clusters(X, centroids):
    """
    Assign each data point to the nearest centroid.
    
    param X: Input data points (numpy array)
    param centroids: Cluster centroids (numpy array)
    return: Cluster assignments (numpy array)
    """
    diff = X[:, None, :] - centroids[None, :, :]  # Broadcasting (m, K, n_features)
    
    distances = np.sum(diff ** 2, axis=2)  # Squared Euclidean distance (m, K)
    
    idx = np.argmin(distances, axis=1)  # Nearest centroid index (m,)
    
    return idx   

def update_centroids(X, labels, K):
    """
    Update centroids by computing the mean of assigned data points.
    
    param X: Input data points (numpy array)
    param labels: Cluster assignments (numpy array)
    param K: Number of centroids
    return: Updated centroids (numpy array)
    """
    return np.array([
        X[labels == k].mean(axis=0)
        for k in range(K)
    ])

def kmeans(X, K, max_iters=100, tol=1e-4):
    """
    Perform K-Means clustering.
    
    param X: Input data points (numpy array)
    param K: Number of clusters
    param max_iters: Maximum number of iterations
    param tol: Tolerance for convergence
    return: Final centroids (numpy array), Cluster assignments (numpy array)
    """
    centroids = initialize_centroids(X, K)

    for i in range(max_iters):
        labels = assign_clusters(X, centroids)
        new_centroids = update_centroids(X, labels, K)

        if np.linalg.norm(new_centroids - centroids) < tol:
            break

        centroids = new_centroids

    return centroids, labels

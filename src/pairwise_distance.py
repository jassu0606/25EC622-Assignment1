import numpy as np
import time


def pairwise_distance_loop(X, Y):
    """Compute pairwise Euclidean distances using loops."""
    D = np.zeros((X.shape[0], Y.shape[0]))

    for i in range(X.shape[0]):
        for j in range(Y.shape[0]):
            D[i, j] = np.sqrt(np.sum((X[i] - Y[j]) ** 2))

    return D


def pairwise_distance_vectorized(X, Y):
    """Compute pairwise Euclidean distances using NumPy vectorization."""
    differences = X[:, np.newaxis, :] - Y[np.newaxis, :, :]
    D = np.sqrt(np.sum(differences ** 2, axis=2))

    return D


if __name__ == "__main__":
    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    Y = np.array([
        [1, 1],
        [2, 2]
    ])

    start = time.perf_counter()
    D_loop = pairwise_distance_loop(X, Y)
    loop_time = time.perf_counter() - start

    start = time.perf_counter()
    D_vectorized = pairwise_distance_vectorized(X, Y)
    vectorized_time = time.perf_counter() - start

    print("Distance matrix using loops:")
    print(D_loop)

    print("\nDistance matrix using vectorization:")
    print(D_vectorized)

    print("\nResults match:", np.allclose(D_loop, D_vectorized))
    print("Loop execution time:", loop_time)
    print("Vectorized execution time:", vectorized_time)

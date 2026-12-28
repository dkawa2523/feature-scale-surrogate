"""Small-mesh reference for the weighted linear pointwise error, not a production solver."""
import numpy as np


def decide(adjoint, Z, w, tau, *, block=16):
    """w is the square root of each output weight. Z has orthonormal columns."""
    if block <= 0 or tau < 0 or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Expected positive weights and block, nonnegative threshold")
    gains = np.empty(len(w))
    for start in range(0, len(w), block):
        end = min(start + block, len(w))
        basis = np.zeros((len(w), end - start))
        np.fill_diagonal(basis[start:end], 1.0)
        columns = adjoint(basis)
        residual = columns - Z @ (Z.T @ columns)
        gains[start:end] = np.linalg.norm(residual, axis=0) / w[start:end]
    return gains, bool(np.all(gains <= tau))

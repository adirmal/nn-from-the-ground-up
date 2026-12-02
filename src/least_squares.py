import numpy as np


def least_squares_loss_and_gradient(w, X, c):
    """
    f(w) = 1/(2m) * ||X^T w - c^T||^2   (same as 1/(2m)*||Aw - b||^2 with X = A^T, c = b^T)
    w: (n, 1)   X: (n, m) samples as columns   c: (1, m) targets
    returns (loss, grad) with grad shaped like w
    """
    m = X.shape[1]                 # number of samples in this batch
    r = X.T @ w - c.T              # residual, one error per sample  (m, 1)
    loss = 0.5 * np.sum(r ** 2) / m
    grad = X @ r / m               # (n, 1)
    return loss, grad
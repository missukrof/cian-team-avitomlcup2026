import numpy as np


def logit_t(base, y, x):
    """t-stat of x in logistic y ~ 1 + base + x."""
    y = y.astype(float)
    X = np.column_stack([np.ones(len(y)), base, x])
    w = np.zeros(3)
    for _ in range(30):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (y - p)
        Hm = (X * (p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(Hm, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    cov = np.linalg.inv(Hm)
    return w[2] / np.sqrt(cov[2, 2]), w[2]

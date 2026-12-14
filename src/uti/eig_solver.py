from scipy.linalg import eig
import numpy as np

def compute_eigensolution(par, D):
    """Compute Eigenvalues lambda and Eigenvectors of a matrix.
    with lambda = -sigma -+ i*omega
    Returns omega [rad/s] and sigma [1/s], modes."""
    if par.backend == "sparse":
        D = D.toarray()
    # eigenvalue problem: -D q = lambda q
    lam, hat_q = eig(-D)
    # sort by magnitude of frequency
    order = np.argsort(np.abs(lam.imag))
    lam = lam[order]
    hat_q = hat_q[:, order]
    return lam, hat_q
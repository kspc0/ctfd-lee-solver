from scipy.linalg import eig
import numpy as np

def compute_eigensolution(par, D):
    """Compute Eigenvalues lam and Eigenvectors hat_q of a matrix.
    with lam = sigma + i*omega
    sigma : growth rate
    omega : frequency"""
    if par.backend == "sparse":
        D = D.toarray()
    # eigenvalue problem: -D q = lambda q
    lam, hat_q = eig(-D)
    # sort by magnitude of frequency
    order = np.argsort(np.abs(lam.imag))
    # sort by growth rate sigma, most unstable first then descending
    #order = np.argsort(-lam.real)
    lam = lam[order]
    hat_q = hat_q[:, order]
    return lam, hat_q
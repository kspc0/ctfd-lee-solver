from scipy.linalg import eig
from scipy.sparse import bmat
import numpy as np


# ======================================================================
# ORIGINAL VERSION: original eigensolver
# # ======================================================================

# def compute_eigensolution(par, D):
#     """Compute Eigenvalues lam and Eigenvectors hat_q of a matrix.
#     with lam = sigma + i*omega
#     sigma : growth rate
#     omega : frequency"""
#     if par.backend == "sparse":
#         D = D.toarray()
#     # eigenvalue problem: -D q = lambda q
#     lam, hat_q = eig(-D)
#     # sort by magnitude of frequency
#     order = np.argsort(np.abs(lam.imag))
#     # sort by growth rate sigma, most unstable first then descending
#     #order = np.argsort(-lam.real)
#     lam = lam[order]
#     hat_q = hat_q[:, order]
#     return lam, hat_q

# ======================================================================
# CURRENT VERSION: staggered grid (space) + staggered leapfrog (time)
# ======================================================================


def compute_eigensolution(LEE):
    A = bmat([[None, LEE.Gp], [LEE.Gu, None]]).toarray()   # None = zero block
    lam, phi = eig(A)

    keep = lam.imag > 0                      # one of each +/- i*omega pair
    lam, phi = lam[keep], phi[:, keep]
    order = np.argsort(lam.imag)             # lowest frequency first
    lam, phi = lam[order], phi[:, order]

    phi = phi / phi[0, :]                    # scale: p = 1 in the first cell
    return lam, phi[:LEE.N, :], phi[LEE.N:, :]

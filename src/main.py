import numpy as np
import logging

from params import Params
from uti.fd_solver import LEESolver
import uti.read_write_data as rw
import uti.plot_figure as pf
from uti.logger import setup_logger
from uti.eig_solver import compute_eigensolution

# main guard
if __name__ == "__main__":
    # create logger object
    setup_logger(logging.INFO) # or DEBUG
    log = logging.getLogger(__name__)
   
    # initialize run parameters from params class
    params = Params()

    # specify directories for reading and writing data
    data_input_directory = "../dat/inp/"
    data_output_directory = "../dat/out/"
    # create unique parameter hash
    param_hash = rw.params_hash(params)
    log.info("Saving results under hash: %s", param_hash)

    # discretize in space
    # spatial discretization gives dq/dt + D q = 0 where D=J d/dx
    LEE = LEESolver(params)

    ### EIGENVALUE SOLVER ###
    # solve eigenvalue problem in time
    # ansatz: q(t) = hat_q * exp(lambda t)
    lam, hat_q = compute_eigensolution(params, LEE.D)
    frequency_eig = lam.imag / (2 * np.pi) # convert [rad] to [Hz]
    growth_rate = lam.real
    # take only one of each imaginary eigenvalue pairs
    log.info("eigenvalue frequency = %s Hz", np.round(frequency_eig[frequency_eig > 1e-6][:1], 2))
    log.debug("Max growth rate: %.3e 1/s", growth_rate.max())

    ### NUMERICAL SOLVER IN TIME ###
    # solve numerically in time
    t, u, p = LEE.solve(params.initial_condition_shape)
    # find dominant frequency in numerical solution of p'(x=0, t) using fourier analysis
    p0 = p[:, 0]
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
    freqs = np.fft.rfftfreq(nfft, params.dt)
    frequency_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]
    log.info("numerical frequency = %.2f Hz", frequency_num)
    # plot pressure field
    pf.graph1D(t, p0, "p'(x=0,t)", data_output_directory + f"/fig/p_x0_{param_hash}.png")
    pf.graph1D(LEE.x, p[-1], "p'(x,t=0.2)", data_output_directory + f"/fig/p_te_{param_hash}.png")
    pf.graph1D(LEE.x, p[0, :], "p'(x,t=0)", data_output_directory + f"/fig/p_t0_{param_hash}.png")

    ### ANALYTICAL SOLVER ###
    # analytical frequency solution of first mode: c/(4L)
    frequency_ana = params.mean_sound_speed / (4 * params.length)
    # time dynamic analytic solution:
    def analytical(params, x, t):
        L, c = params.length, params.mean_sound_speed
        w = np.pi * c / (2 * L)
        X, T = np.meshgrid(x, t) # shape (nt, nx)
        p = np.cos(np.pi * X / (2 * L)) * np.cos(w * T)
        u = 1.0/ (params.mean_density * c) * np.sin(np.pi * X / (2 * L)) * np.sin(w * T)
        return u, p
    log.info("analytical frequency = %.2f Hz", frequency_ana)

    # animate pressure and velocity fields comparing analytical and numerical solution
    u_ana, p_ana = analytical(params, LEE.x, t)
    pf.animate(LEE.x, t, p, "p' [Pa]", data_output_directory + f"gif/p_{param_hash}.gif", ref=p_ana)
    #pf.animate(FDSolver.x, t, u, "u' [m/s]", data_output_directory + f"gif/u_{param_hash}.gif", ref=u_ana)

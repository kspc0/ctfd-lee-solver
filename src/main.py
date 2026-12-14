import numpy as np
import logging

from params import Params
from uti.fd_solver import LEESolver
import uti.read_write_data as rw
import uti.plot_figure as pf
from uti.logger import setup_logger

# main guard
if __name__ == "__main__":
    # initialize run parameters from params class
    params = Params()

    # specify directories for reading and writing data
    data_input_directory = "../dat/inp/"
    data_output_directory = "../dat/out/"
    # create unique parameter hash
    param_hash = rw.params_hash(params)

    # create logger object
    setup_logger(logging.INFO) # or DEBUG
    log = logging.getLogger(__name__)

    # run solver
    FDSolver = LEESolver(params, backend="sparse")
    t, u, p = FDSolver.solve(params.initial_condition_shape)

    # postprocessing
    # find dominant frequency in numerical solution of p'(x=0, t) using fourier
    p0 = p[:, 0]
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
    freqs = np.fft.rfftfreq(nfft, params.dt)
    f_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]

    # analytical frequency solution: c/(4L)
    f_ana = params.mean_sound_speed / (4 * params.length)
    # time dynamic analytic solution:
    def analytical(params, x, t):
        L, c = params.length, params.mean_sound_speed
        w = np.pi * c / (2 * L)
        X, T = np.meshgrid(x, t) # shape (nt, nx)
        p = np.cos(np.pi * X / (2 * L)) * np.cos(w * T)
        u = 1.0/ (params.mean_density * c) * np.sin(np.pi * X / (2 * L)) * np.sin(w * T)
        return u, p

    log.info("numerical frequency = %.2f Hz", f_num)
    log.info("analytical frequency = %.2f Hz", f_ana)

    # save collected data to csv file
    #rw.save_data(data_output_directory + "output_file.csv", y, mode="a")

    # plot pressure field
    log.info("Saving results under hash: %s", param_hash)
    pf.graph1D(t, p0, "p'(x=0,t)", data_output_directory + f"/fig/p_x0_{param_hash}.png")
    pf.graph1D(FDSolver.x, p[-1], "p'(x,t=0.2)", data_output_directory + f"/fig/p_te_{param_hash}.png")
    pf.graph1D(FDSolver.x, p[0, :], "p'(x,t=0)", data_output_directory + f"/fig/p_t0_{param_hash}.png")

    # animate pressure and velocity fields
    u_ana, p_ana = analytical(params, FDSolver.x, t)
    pf.animate(FDSolver.x, t, p, "p' [Pa]", data_output_directory + f"gif/p_{param_hash}.gif", ref=p_ana)
    #pf.animate(FDSolver.x, t, u, "u' [m/s]", data_output_directory + f"gif/u_{param_hash}.gif", ref=u_ana)
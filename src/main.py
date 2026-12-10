import numpy as np
import logging

from params import Params
from uti.fd_solver import LEESolver
import uti.read_write_data as rw
import uti.plot_figure as pf
from uti.logger import setup_logger

# specify directories for reading and writing data
data_input_directory = "../dat/inp/"
data_output_directory = "../dat/out/"


# main guard
if __name__ == "__main__":
    # initialize run parameters from params class
    params = Params()

    # create logger object
    setup_logger(logging.INFO) # or DEBUG
    log = logging.getLogger(__name__)

    # run solver
    FDSolver = LEESolver(params, backend="sparse")
    t, u, p = FDSolver.solve()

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
        L, c, A = params.length, params.mean_sound_speed, params.p_amplitude
        w = np.pi * c / (2 * L)
        X, T = np.meshgrid(x, t) # shape (nt, nx)
        p = A * np.cos(np.pi * X / (2 * L)) * np.cos(w * T)
        u = A / (params.mean_density * c) * np.sin(np.pi * X / (2 * L)) * np.sin(w * T)
        return u, p

    log.info("numerical frequency = %.2f Hz", f_num)
    log.info("analytical frequency = %.2f Hz", f_ana)

    # save collected data to csv file
    #rw.save_data(data_output_directory + "output_file.csv", y, mode="a")

    # plot pressure field
    pf.graph1D(t, p0, "p'(x=0,t)", rw.unique_path(data_output_directory + "/fig/p_x0.png"))
    pf.graph1D(FDSolver.x, p[-1], "p'(x,t_end)", rw.unique_path(data_output_directory + "/fig/p_t"))
    pf.graph1D(FDSolver.x, p[0, :], "p'(x,0)", rw.unique_path(data_output_directory + "/fig/p_t0"))

    # animate pressure and velocity fields
    u_ana, p_ana = analytical(params, FDSolver.x, t)
    pf.animate(FDSolver.x, t, p, "p' [Pa]", rw.unique_path(data_output_directory + "gif/p.gif"), ref=p_ana)
    pf.animate(FDSolver.x, t, u, "u' [m/s]", rw.unique_path(data_output_directory + "gif/u.gif"), ref=u_ana)
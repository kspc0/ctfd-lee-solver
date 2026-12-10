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

    # analytical comparison closed-open: c/(4L)
    f_ana = params.mean_sound_speed / (4 * params.length)

    log.info("numerical frequency = %.2f Hz", f_num)
    log.info("analytical frequency = %.2f Hz", f_ana)

    # save collected data to csv file
    #rw.save_data(data_output_directory + "output_file.csv", y, mode="a")

    # plot pressure field
    pf.plot(t, p0, "p'(x=0,t)", data_output_directory)
    pf.plot(FDSolver.x, p[-1], "p'(x,t_end)", data_output_directory)
    #pf.plot(FDSolver.x, p[0, :], "p'(x,0)", data_output_directory)
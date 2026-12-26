import os
import numpy as np
import logging

from params import Params
from uti.fd_solver import LEESolver
import uti.read_write_data as rw
import uti.plot_figure as pf
from uti.logger import setup_logger

# main guard
if __name__ == "__main__":
    # make sure the output folders exist
    for folder in ("../log", "../dat/out/fig", "../dat/out/gif"):
        os.makedirs(folder, exist_ok=True)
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

    # discretize in space (staggered grid): du/dt = Gu p, dp/dt = Gp u
    LEE = LEESolver(params)
    log.info("cells = %d, CFL = %.3f", LEE.N, LEE.cfl)

    ### NUMERICAL SOLVER IN TIME ###
    # leapfrog: p at t, u at t_u = t + dt/2
    t, t_u, u, p = LEE.solve(params.initial_condition_shape)
    # find dominant frequency of p' in the first cell (next to the closed end) using fourier analysis
    p0 = p[:, 0]
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
    freqs = np.fft.rfftfreq(nfft, params.dt)
    frequency_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]
    log.info("numerical frequency = %.2f Hz", frequency_num)
    # plot pressure field
    pf.graph1D(t, p0, "p'(x=dx/2,t)", data_output_directory + f"/fig/p_x0_{param_hash}.png")
    pf.graph1D(LEE.x, p[-1], f"p'(x,t={params.t_end})", data_output_directory + f"/fig/p_te_{param_hash}.png")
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

    # u and p live at different points and times, so evaluate each on its own grid
    _, p_ana = analytical(params, LEE.x, t)
    u_ana, _ = analytical(params, LEE.x_u, t_u)
    # error against analytic solution (only valid for the "mode" initial condition)
    if params.initial_condition_shape == "mode":
        log.info("max error p' = %.3e, u' = %.3e",
                 np.max(np.abs(p - p_ana)), np.max(np.abs(u - u_ana)))
    pf.animate(LEE.x, t, p, "p' [Pa]", data_output_directory + f"gif/p_{param_hash}.gif", ref=p_ana)
    #pf.animate(LEE.x_u, t_u, u, "u' [m/s]", data_output_directory + f"gif/u_{param_hash}.gif", ref=u_ana)

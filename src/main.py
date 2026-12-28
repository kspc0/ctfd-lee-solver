# import os
# import numpy as np
# import logging

# from params import Params
# from uti.fd_solver import LEESolver
# import uti.read_write_data as rw
# import uti.plot_figure as pf
# from uti.logger import setup_logger
# # from uti.eig_solver import compute_eigensolution

# # main guard
# if __name__ == "__main__":
#     # make sure the output folders exist
#     for folder in ("../log", "../dat/out/fig", "../dat/out/gif"):
#         os.makedirs(folder, exist_ok=True)
#     # create logger object
#     setup_logger(logging.INFO) # or DEBUG
#     log = logging.getLogger(__name__)
   
#     # initialize run parameters from params class
#     params = Params()

#     # specify directories for reading and writing data
#     data_input_directory = "../dat/inp/"
#     data_output_directory = "../dat/out/"
#     # create unique parameter hash
#     param_hash = rw.params_hash(params)
#     log.info("Saving results under hash: %s", param_hash)

#     # discretize in space (staggered grid): du/dt = Gu p, dp/dt = Gp u
#     LEE = LEESolver(params)
#     log.info("cells = %d, CFL = %.3f", LEE.N, LEE.cfl)

#     # EVP left out for now (written for the old matrix LEE.D)
#     # ### EIGENVALUE SOLVER ###
#     # # solve eigenvalue problem in time
#     # # ansatz: q(t) = hat_q * exp(lambda t)
#     # lam, hat_q = compute_eigensolution(params, LEE.D)
#     # frequency_eig = lam.imag / (2 * np.pi) # convert [rad] to [Hz]
#     # growth_rate = lam.real
#     # # take only one of each imaginary eigenvalue pairs
#     # log.info("eigenvalue frequency = %s Hz", np.round(frequency_eig[frequency_eig > 1e-6][:1], 2))
#     # log.debug("Max growth rate: %.3e 1/s", growth_rate.max())

#     ### NUMERICAL SOLVER IN TIME ###
#     # leapfrog: p at t, u at t_u = t + dt/2
#     t, t_u, u, p = LEE.solve() 
#     # find dominant frequency of p' in the first cell (next to the closed end) using fourier analysis
#     p0 = p[:, 0]
#     nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
#     freqs = np.fft.rfftfreq(nfft, params.dt)
#     frequency_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]
#     log.info("numerical frequency = %.2f Hz", frequency_num)
#     # plot pressure field
#     pf.graph1D(t, p0, "p'(x=dx/2,t)", os.path.join(data_output_directory, "fig", f"p_x0_{param_hash}.png"))
#     pf.graph1D(LEE.x, p[-1], f"p'(x,t={params.t_end})", os.path.join(data_output_directory, "fig", f"p_te_{param_hash}.png"))
#     pf.graph1D(LEE.x, p[0, :], "p'(x,t=0)", os.path.join(data_output_directory, "fig", f"p_t0_{param_hash}.png"))

#     ### ANALYTICAL SOLVER ###
#     # analytical frequency solution of first mode: c/(4L)
#     frequency_ana = params.mean_sound_speed / (4 * params.length)
#     # time dynamic analytic solution:
#     def analytical(params, x, t):
#         L, c = params.length, params.mean_sound_speed
#         w = np.pi * c / (2 * L)
#         X, T = np.meshgrid(x, t) # shape (nt, nx)
#         p = np.cos(np.pi * X / (2 * L)) * np.cos(w * T)
#         u = 1.0/ (params.mean_density * c) * np.sin(np.pi * X / (2 * L)) * np.sin(w * T)
#         return u, p
#     log.info("analytical frequency = %.2f Hz", frequency_ana)

#     # u and p live at different points and times, so evaluate each on its own grid
#     _, p_ana = analytical(params, LEE.x, t)
#     u_ana, _ = analytical(params, LEE.x_u, t_u)
#     # error against analytic solution (only valid for the "mode" initial condition)
#     if params.initial_condition_shape == "mode":
#         log.info("max error p' = %.3e, u' = %.3e",
#                  np.max(np.abs(p - p_ana)), np.max(np.abs(u - u_ana)))
#     pf.animate(LEE.x, t, p, "p' [Pa]", os.path.join(data_output_directory, "gif", f"p_{param_hash}.gif"), ref=p_ana)
#     #pf.animate(LEE.x_u, t_u, u, "u' [m/s]", os.path.join(data_output_directory, "gif", f"u_{param_hash}.gif"), ref=u_ana)

import os
import numpy as np
import logging

from params import Params
from uti.fd_solver import LEESolver
import uti.read_write_data as rw
import uti.plot_figure as pf
from uti.logger import setup_logger
# from uti.eig_solver import compute_eigensolution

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

    # EVP left out for now (written for the old matrix LEE.D)
    # ### EIGENVALUE SOLVER ###
    # # solve eigenvalue problem in time
    # # ansatz: q(t) = hat_q * exp(lambda t)
    # lam, hat_q = compute_eigensolution(params, LEE.D)
    # frequency_eig = lam.imag / (2 * np.pi) # convert [rad] to [Hz]
    # growth_rate = lam.real
    # # take only one of each imaginary eigenvalue pairs
    # log.info("eigenvalue frequency = %s Hz", np.round(frequency_eig[frequency_eig > 1e-6][:1], 2))
    # log.debug("Max growth rate: %.3e 1/s", growth_rate.max())

    ### NUMERICAL SOLVER IN TIME ###
    # leapfrog: p at t, u at t_u = t + dt/2
    t, t_u, u, p = LEE.solve() 
    # find dominant frequency of p' in the first cell (next to the closed end) using fourier analysis
    p0 = p[:, 0]
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
    freqs = np.fft.rfftfreq(nfft, params.dt)
    frequency_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]
    log.info("numerical frequency = %.2f Hz", frequency_num)
    # plot pressure field
    pf.graph1D(t, p0, "p'(x=dx/2,t)", os.path.join(data_output_directory, "fig", f"p_x0_{param_hash}.png"))
    pf.graph1D(LEE.x, p[-1], f"p'(x,t={params.t_end})", os.path.join(data_output_directory, "fig", f"p_te_{param_hash}.png"))
    pf.graph1D(LEE.x, p[0, :], "p'(x,t=0)", os.path.join(data_output_directory, "fig", f"p_t0_{param_hash}.png"))

    ### ANALYTICAL SOLVER ###
    # analytical frequency: f = (2m+1) c / (4L), "mode3" is the second mode (m = 1)
    m_ref = 1 if params.initial_condition_shape == "mode3" else 0
    frequency_ana = (2 * m_ref + 1) * params.mean_sound_speed / (4 * params.length)
    # time dynamic analytic solution, matching the chosen initial condition:
    def analytical(params, x, t):
        L, c, rho = params.length, params.mean_sound_speed, params.mean_density
        shape = params.initial_condition_shape
        if shape == "mode":
            modes, amps = [0], [1.0]
        elif shape == "mode3":
            modes, amps = [1], [1.0]
        elif shape == "slope":               # Fourier series of 1 - x/L
            modes = np.arange(200)
            amps = 8 / ((2 * modes + 1) * np.pi) ** 2
        else:
            return None, None                # no reference (pulse)

        u, p = np.zeros((t.size, x.size)), np.zeros((t.size, x.size))
        for m, a in zip(modes, amps):
            k = (2 * m + 1) * np.pi / (2 * L)
            p += a * np.outer(np.cos(c * k * t), np.cos(k * x))
            u += a / (rho * c) * np.outer(np.sin(c * k * t), np.sin(k * x))
        return u, p
    log.info("analytical frequency = %.2f Hz", frequency_ana)

    # u and p live at different points and times, so evaluate each on its own grid
    _, p_ana = analytical(params, LEE.x, t)
    u_ana, _ = analytical(params, LEE.x_u, t_u)
    # error against analytic solution (not available for "pulse")
    if p_ana is not None:
        log.info("max error p' = %.3e, u' = %.3e",
                 np.max(np.abs(p - p_ana)), np.max(np.abs(u - u_ana)))
    pf.animate(LEE.x, t, p, "p' [Pa]", os.path.join(data_output_directory, "gif", f"p_{param_hash}.gif"), ref=p_ana)
    #pf.animate(LEE.x_u, t_u, u, "u' [m/s]", os.path.join(data_output_directory, "gif", f"u_{param_hash}.gif"), ref=u_ana)

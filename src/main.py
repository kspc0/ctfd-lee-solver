import numpy as np

from params import Params
from uti.fd_solver import LEESolver

# main guard
if __name__ == "__main__":
    # preprocessing
    params = Params()

    # solver
    t, u, p = LEESolver(params, backend="sparse").solve()

    # postprocessing
    # find dominant frequency in numerical solution of p'(x=0, t) using fourier
    p0 = p[:, 0]
    nfft = 2 ** int(np.ceil(np.log2(len(t) * 16)))
    freqs = np.fft.rfftfreq(nfft, params.dt)
    f_num = freqs[np.argmax(np.abs(np.fft.rfft(p0 * np.hanning(len(p0)), nfft)))]

    # analytical comparison closed-open: c/(4L)
    f_ana = params.mean_sound_speed / (4 * params.length)

    print(f"numerical frequency = {f_num:.2f} Hz")
    print(f"analytical frequency = {f_ana:.2f} Hz")

    # todo: call a utils function to save images under /dat/out/...
import numpy as np

from params import Params

# reads settings from params, executes FD solver

# main guard
if __name__ == "__main__":
    # preprocessing
    params = Params()
    c = self.params.mean_sound_speed
    print(f"Sound speed: {c:.1f} m/s")

    # using FD solver (create FDSolver object, set BC, solve in space?)
    # time: 
    # - numerical integration
    # - euler eigenvalue problem

    # postprocessing
    # call a utils function to save images under /dat/out/...
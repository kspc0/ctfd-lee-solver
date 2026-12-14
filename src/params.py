from dataclasses import dataclass
import numpy as np

@dataclass
class Params:
    # physical parameters
    mean_pressure: float = 101325         # [Pa]
    mean_density: float = 1.225           # [kg/m^3]
    length: float = 1.0                   # [m]
    gamma: float = 1.4                    # [-]
    bc_west: str = "closed"               # closed end dirichlet u'=0
    bc_east: str = "open"                 # opened end dirichlet p'=0
    initial_condition_shape: str = "mode" # shape of initial condition of pressure

    # simulation parameters
    mesh_resolution: int = 51             # number of grid nodes; cells = mesh_resolution -1
    dt: float = 2e-5                      # time step [s]
    t_end: float = 0.1                    # end time [s]
    backend: str = "sparse"               # "dense" or "sparse" matrix allocations

    # properties to update variable automatically if changed parameters
    @property
    def mean_sound_speed(self) -> float:
        return np.sqrt(self.gamma * self.mean_pressure / self.mean_density)
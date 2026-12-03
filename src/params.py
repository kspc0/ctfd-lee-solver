from dataclasses import dataclass, field
import numpy as np

@dataclass
class Params:
    mean_pressure: float = 101325 # [kg/m^3]
    mean_density: float = 1.225 # [Pa]
    length: float = 1.0 # [m] 
    isentropic_coefficient: float = 1.4 # [-]

    @property # updates variable automatically if changed parameters
    def mean_sound_speed(self) -> float:
        return np.sqrt(self.isentropic_coefficient * self.mean_pressure / self.mean_density)
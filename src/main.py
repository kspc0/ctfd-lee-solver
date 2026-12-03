import numpy as np

from params import Params

class Main:
    def __init__(self, params: Params):
        self.params = params

    def run(self):
        c = self.params.mean_sound_speed
        print(f"Sound speed: {c:.1f} m/s")


# main guard
if __name__ == "__main__":
    params = Params()
    Main(params).run()
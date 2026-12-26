import numpy as np
from scipy.sparse import diags


class LEESolver:
    """
    homogeneous 1D linearized Euler equations for low Mach number base flow
        momentum:  rho0 * du'/dt + dp'/dx = 0
        pressure:  dp'/dt + gamma*p0 * du'/dx = 0
    staggered grid in space, staggered leapfrog in time.

    grid with N cells (closed end at x=0, open end at x=L):
        face:  0       1       2            N-1      N
               |  p_0  |  p_1  |    ...      | p_N-1 |
    p' : cell centres i = 0..N-1, at times  n*dt
    u' : faces        j = 1..N,   at times (n+1/2)*dt   (u_0 = 0, not an unknown)

    semi-discrete system:  du/dt = Gu p ,  dp/dt = Gp u
    """

    def __init__(self, params):
        self.par = params

        if (self.par.bc_west, self.par.bc_east) != ("closed", "open"):
            raise NotImplementedError("only closed (west) / open (east) is implemented")

        self.N = self.par.mesh_resolution                    # number of cells
        self.dx = self.par.length / self.N
        self.x = (np.arange(self.N) + 0.5) * self.dx         # cell centres (p')
        self.x_u = np.arange(self.N + 1) * self.dx           # all faces (u'), incl. face 0

        self.cfl = self.par.mean_sound_speed * self.par.dt / self.dx
        if self.cfl > 1.0:
            raise ValueError(f"CFL = {self.cfl:.3f} > 1, leapfrog is unstable: reduce dt")

        self.build_operators()

    def build_operators(self):
        """Build Gu (rows: faces 1..N, cols: cells) and Gp (rows: cells, cols: faces 1..N)."""
        N, dx = self.N, self.dx

        # momentum: du_j/dt = (p_{j-1} - p_j) / (rho0 dx)
        main = np.ones(N)
        main[-1] = 2.0          # open end: ghost cell p_N = -p_{N-1}
        self.Gu = diags([main, -np.ones(N - 1)], [0, 1], format="csr") / (self.par.mean_density * dx)

        # pressure: dp_i/dt = gamma p0 (u_i - u_{i+1}) / dx
        # closed end: u_0 = 0, so the first row only has -u_1
        self.Gp = diags([-np.ones(N), np.ones(N - 1)], [0, -1], format="csr") * (
            self.par.gamma * self.par.mean_pressure / dx)

        if self.par.backend == "dense":
            self.Gu, self.Gp = self.Gu.toarray(), self.Gp.toarray()

    def initial_condition(self, initial_condition_shape="mode"):
        """p'(x, t=0) at the cell centres. u'(x, t=0) = 0."""
        L = self.par.length
        if initial_condition_shape == "mode":
            return np.cos(np.pi * self.x / (2 * L))
        if initial_condition_shape == "slope":
            return 1 - self.x / L
        raise ValueError(f"unknown initial condition: {initial_condition_shape}")

    def solve(self, initial_condition_shape):
        """
        Leapfrog time marching.
        Returns t_p, t_u, u'(t_u, x_u), p'(t_p, x)
        """
        dt = self.par.dt
        nt = int(round(self.par.t_end / dt))

        p = self.initial_condition(initial_condition_shape)   # p^0
        u = 0.5 * dt * (self.Gu @ p)                          # start-up: u^{1/2}, with u^0 = 0

        p_hist = np.empty((nt + 1, self.N))
        u_hist = np.zeros((nt + 1, self.N + 1))               # column 0 stays zero (closed end)
        p_hist[0], u_hist[0, 1:] = p, u

        for n in range(nt):
            p = p + dt * (self.Gp @ u)                        # p^{n+1}
            u = u + dt * (self.Gu @ p)                        # u^{n+3/2}
            p_hist[n + 1], u_hist[n + 1, 1:] = p, u

        t_p = np.arange(nt + 1) * dt
        t_u = t_p + 0.5 * dt
        return t_p, t_u, u_hist, p_hist

import numpy as np
from scipy.sparse import dok_matrix, identity
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve


class LEESolver:
    """
    homogeneous 1D linearized Euler equations for low Mach number base flow
        momentum:  rho0 * du'/dt + dp'/dx = 0
        pressure:  dp'/dt + gamma*p0 * du'/dx = 0
    rewrite system in terms of vector of unknowns q = [u', p'] as
        dq/dt + J dq/dx = 0
    where J is the constant jacobian matrix
    spatial discretization gives dq/dt + D q = 0 where D=J d/dx
    """

    def __init__(self, params, backend="dense"):
        self.par = params

        self.step_size = self.par.length / (self.par.mesh_resolution - 1)  # uniform grid spacing dx
        self.x = np.linspace(0, self.par.length, self.par.mesh_resolution) # node coordinates

        self.backend = backend

        # Jacobian matrix J (2x2)
        #   rows k = equations (momentum, pressure)
        #   columns m = unkowns (u', p')
        self.J = np.array([[0.0, 1.0 / self.par.mean_density],
                           [self.par.gamma * self.par.mean_pressure, 0.0]])

        self.D = self.allocate_system()     # spatial operator
        self.set_inner()
        self.set_boundary_conditions("W", self.par.bc_west)
        self.set_boundary_conditions("E", self.par.bc_east)
        self.prepare_time_stepping()        

    def allocate_system(self):
        """Allocate the spatial operator D (2n x 2n)."""
        node_count = 2 * self.par.mesh_resolution
        # allocate space for empty matrix D, either dense or sparse
        if self.backend == "dense":
            return np.zeros((node_count, node_count), dtype=float)
        elif self.backend == "sparse":
            # only store non-zero entries (saves memory)
            return dok_matrix((node_count, node_count), dtype=float)

    def index(self, i, k):
        """Global index of unknown k at node i.
        order as: [u0, p0, u1, p1, ...]
        """
        return 2 * i + k

    def set_inner(self):
        """Fill the rows of all interior nodes (1 ... n-2) inside the spatial operator D."""
        for i in range(1, self.par.mesh_resolution - 1): # loop over nodes i
            for k in range(2):                           # loop over 2 equations k
                row = self.index(i, k)                     # get current index
                for m in range(2):                       # loop over unknowns m it couples to
                    if self.J[k, m] != 0.0: # skip zero entries to avoid writing explicit zeros in sparse matrices
                        # central difference: +1/(2dx) on the east neighbour
                        self.D[row, self.index(i + 1, m)] = self.J[k, m] / (2 * self.step_size)
                        # central difference: -1/(2dx) on the west neighbour
                        self.D[row, self.index(i - 1, m)] = -self.J[k, m] / (2 * self.step_size)

    def set_boundary_conditions(self, side, bc_type):
        """Overwrite the two rows (u', p') of the boundary nodes.
        side:    'W' (node 0) or 'E' (node n-1)
        bc_type: closed end u' = 0
                 opened end p' = 0
        """
        # WEST
        if side == "W":
            i = 0
            nodes =  [0, 1, 2]
            w = np.array([-3.0, 4.0, -1.0]) / (2 * self.step_size)
        # EAST
        elif side == "E":
            i = self.par.mesh_resolution -1
            nodes = [self.par.mesh_resolution - 1, self.par.mesh_resolution - 2, self.par.mesh_resolution - 3]
            w = np.array([3.0, -4.0, 1.0]) / (2 * self.step_size)
        # set the prescribed variable
        if bc_type == "closed":
            k_bc = 0
        elif bc_type == "open":
            k_bc = 1

        for k in range(2):
            if k == k_bc:
                continue # row stays zero
            row = self.index(i, k)
            for m in range(2):
                if self.J[k, m] != 0.0:
                    for node, wt in zip(nodes, w):
                        self.D[row, self.index(node, m)] = self.J[k, m] * wt

    def prepare_time_stepping(self):
        """Backward Euler: (I + dt*D) q^{n+1} = q^n. Matrix is constant -> factorize once."""
        N = 2 * self.par.mesh_resolution
        dt = self.par.dt
        # factorize dense sytem directly
        if self.backend == "dense":
            A = np.eye(N) + dt * self.D
            lu = lu_factor(A)
            self._solve = lambda rhs: lu_solve(lu, rhs)
        elif self.backend == "sparse":
        # convert sparse assembly storage to CSC before solving
            A = identity(N, format="csc") + dt * self.D.tocsc()
            self._solve = splu(A).solve

    def initial_condition(self, initial_condition_shape="mode"):
        q = np.zeros(2 * self.par.mesh_resolution)
        L = self.par.length
        if initial_condition_shape == "mode":
            q[1::2] = np.cos(np.pi * self.x / (2 * L))
        elif initial_condition_shape == "slope":
            q[1::2] = 1 - self.x / L
        return q

    def solve(self, initial_condition_shape):
        """Solve in time. Return t, u'(t,x), p'(t,x)."""
        nt = int(round(self.par.t_end / self.par.dt)) # number of time steps
        # set initial condition
        q = self.initial_condition(initial_condition_shape)
        # create data array for storing transient solution vector q
        history = np.empty((nt + 1, q.size))
        history[0] = q
        # march in preudo-time:
        for step in range(nt):
            # solve (I + dt*D) q^{n+1} = q^n
            q = self._solve(q)
            history[step + 1] = q
        # convert back to physical time scale
        t = np.arange(nt + 1) * self.par.dt
        return t, history[:, 0::2], history[:, 1::2]


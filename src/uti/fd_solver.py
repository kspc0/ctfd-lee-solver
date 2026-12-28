import numpy as np
from scipy.sparse import diags


# ======================================================================
# ORIGINAL VERSION: collocated grid + backward Euler (kept for reference)
# ======================================================================
# import numpy as np
# from scipy.sparse import dok_matrix, identity
# from scipy.sparse.linalg import splu
# from scipy.linalg import lu_factor, lu_solve
#
#
# class LEESolver:
#     """
#     homogeneous 1D linearized Euler equations for low Mach number base flow
#         momentum:  rho0 * du'/dt + dp'/dx = 0
#         pressure:  dp'/dt + gamma*p0 * du'/dx = 0
#     rewrite system in terms of vector of unknowns q = [u', p'] as
#         dq/dt + J dq/dx = 0
#     where J is the constant jacobian matrix
#     """
#
#     def __init__(self, params):
#         self.par = params
#
#         self.step_size = self.par.length / (self.par.mesh_resolution - 1)  # uniform grid spacing dx
#         self.x = np.linspace(0, self.par.length, self.par.mesh_resolution) # node coordinates
#
#         # Jacobian matrix J (2x2)
#         #   rows k = equations (momentum, pressure)
#         #   columns m = unkowns (u', p')
#         self.J = np.array([[0.0, 1.0 / self.par.mean_density],
#                            [self.par.gamma * self.par.mean_pressure, 0.0]])
#
#         self.D = self.allocate_system()     # spatial operator
#         self.set_inner()
#         self.set_boundary_conditions("W", self.par.bc_west)
#         self.set_boundary_conditions("E", self.par.bc_east)
#         self.prepare_time_stepping()        
#
#     def allocate_system(self):
#         """Allocate the spatial operator D (2n x 2n)."""
#         node_count = 2 * self.par.mesh_resolution
#         # allocate space for empty matrix D, either dense or sparse
#         if self.par.backend == "dense":
#             return np.zeros((node_count, node_count), dtype=float)
#         elif self.par.backend == "sparse":
#             # only store non-zero entries (saves memory)
#             return dok_matrix((node_count, node_count), dtype=float)
#
#     def index(self, i, k):
#         """Global index of unknown k at node i.
#         order as: [u0, p0, u1, p1, ...]
#         """
#         return 2 * i + k
#
#     def set_inner(self):
#         """Fill the rows of all interior nodes (1 ... n-2) inside the spatial operator D."""
#         for i in range(1, self.par.mesh_resolution - 1): # loop over nodes i
#             for k in range(2):                           # loop over 2 equations k
#                 row = self.index(i, k)                     # get current index
#                 for m in range(2):                       # loop over unknowns m it couples to
#                     if self.J[k, m] != 0.0: # skip zero entries to avoid writing explicit zeros in sparse matrices
#                         # central difference: +1/(2dx) on the east neighbour
#                         self.D[row, self.index(i + 1, m)] = self.J[k, m] / (2 * self.step_size)
#                         # central difference: -1/(2dx) on the west neighbour
#                         self.D[row, self.index(i - 1, m)] = -self.J[k, m] / (2 * self.step_size)
#
#     def set_boundary_conditions(self, side, bc_type):
#         """Overwrite the two rows (u', p') of the boundary nodes.
#         side:    'W' (node 0) or 'E' (node n-1)
#         bc_type: closed end u' = 0
#                  opened end p' = 0
#         """
#         # WEST
#         if side == "W":
#             i = 0
#             nodes =  [0, 1, 2]
#             w = np.array([-3.0, 4.0, -1.0]) / (2 * self.step_size)
#         # EAST
#         elif side == "E":
#             i = self.par.mesh_resolution -1
#             nodes = [self.par.mesh_resolution - 1, self.par.mesh_resolution - 2, self.par.mesh_resolution - 3]
#             w = np.array([3.0, -4.0, 1.0]) / (2 * self.step_size)
#         # set the prescribed variable
#         if bc_type == "closed":
#             k_bc = 0
#         elif bc_type == "open":
#             k_bc = 1
#
#         for k in range(2):
#             if k == k_bc:
#                 continue # row stays zero
#             row = self.index(i, k)
#             for m in range(2):
#                 if self.J[k, m] != 0.0:
#                     for node, wt in zip(nodes, w):
#                         self.D[row, self.index(node, m)] = self.J[k, m] * wt
#
#     def prepare_time_stepping(self):
#         """Backward Euler: (I + dt*D) q^{n+1} = q^n. Matrix is constant -> factorize once."""
#         N = 2 * self.par.mesh_resolution
#         dt = self.par.dt
#         # factorize dense sytem directly
#         if self.par.backend == "dense":
#             A = np.eye(N) + dt * self.D
#             lu = lu_factor(A)
#             self._solve = lambda rhs: lu_solve(lu, rhs)
#         elif self.par.backend == "sparse":
#         # convert sparse assembly storage to CSC before solving
#             A = identity(N, format="csc") + dt * self.D.tocsc()
#             self._solve = splu(A).solve
#
#     def initial_condition(self, initial_condition_shape="mode"):
#         q = np.zeros(2 * self.par.mesh_resolution)
#         L = self.par.length
#         if initial_condition_shape == "mode":
#             q[1::2] = np.cos(np.pi * self.x / (2 * L))
#         elif initial_condition_shape == "slope":
#             q[1::2] = 1 - self.x / L
#         return q
#
#     def solve(self, initial_condition_shape):
#         """Solve in time. Return t, u'(t,x), p'(t,x)."""
#         nt = int(round(self.par.t_end / self.par.dt)) # number of time steps
#         # set initial condition
#         q = self.initial_condition(initial_condition_shape)
#         # create data array for storing transient solution vector q
#         history = np.empty((nt + 1, q.size))
#         history[0] = q
#         # march in preudo-time:
#         for step in range(nt):
#             # solve (I + dt*D) q^{n+1} = q^n
#             q = self._solve(q)
#             history[step + 1] = q
#         # convert back to physical time scale
#         t = np.arange(nt + 1) * self.par.dt
#         return t, history[:, 0::2], history[:, 1::2]


# ======================================================================
# CURRENT VERSION: staggered grid (space) + staggered leapfrog (time)
# ======================================================================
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

        self.N = self.par.mesh_resolution # number of cells N
        self.dx = self.par.length / self.N  # length of one single cell
        self.x = (np.arange(self.N) + 0.5) * self.dx # number of p points , cell centers
        self.x_u = np.arange(self.N +1) * self.dx # number of u points, cell faces

        # cfl number computation
        self.cfl = self.par.mean_sound_speed * self.par.dt / self.dx
        if self.cfl > 1.0:
            raise ValueError(f"CFL = {self.cfl:.3f} > 1, time step is unstable try reducing dt")

        self.build_operators()

    def build_operators(self):
        """ Building Gu and Gp operators"""
        """ Gu (rows: faces 1..N, cols: cell centers p) and Gp (rows: cell centers p, cols: faces 1..N)""" 

        """Gu needs two: interior and open end ghost cell"""
        N, dx = self.N, self.dx

        # momentum: du_j/dt = (p_{j-1} - p_j) / (rho0 dx)
        main = np.ones(N)
        main[-1] = 2.0 # open-end ghost cell BC
        self.Gu = diags([main, -np.ones(N-1)],[0, 1], format="csr") / (self.par.mean_density * dx )

        """Gp needs only one function"""
        # pressure: dp_i/dt = gamma p0 (u_i - u_{i+1}) / dx
        # closed end: u_0 = 0, so the first row only has -u_1
        self.Gp = (diags([-np.ones(N), np.ones(N-1)], [0, -1], format = "csr") * self.par.gamma * self.par.mean_pressure ) / dx

        """Dense and sparse matrix support"""
        if self.par.backend == "dense":
            self.Gu, self.Gp = self.Gu.toarray(), self.Gp.toarray() #normal dense 2d array ( includes even zeros )
        
    def initial_condition(self):
        """Initial conditions"""
        """p'(x, t=0) at the cell centres. u'(x, t=0) = 0."""
        shape = self.par.initial_condition_shape
        if shape == "mode":
            return np.cos((np.pi* self.x) / (2.0 * self.par.length) )
        if shape == "slope":
            return 1 - (self.x / self.par.length)
        if shape == "mode3":
            return np.cos(3 * np.pi * self.x / (2 * self.par.length))
        if shape == "pulse":
            return np.exp(-(self.x / (0.1 * self.par.length)) ** 2)
        raise ValueError(f"Initial condition is unknown or invalid: {shape}")

    def solve(self):
        """
        Leapfrog explicit timestep
        Returns t_p, t_u, u'(t_u, x_u), p'(t_p, x)
        """
        dt = self.par.dt # one time step
        nt = int(round(self.par.t_end / dt)) # total number of loops : n_t = t_end / dt

        p = self.initial_condition() # p^0
        u = 0.5 * (dt) * (self.Gu @ p ) # u^1/2 since u^0 = 0

        # Logging of p and u (note: nt + 1 to also hold t = 0 ) 
        p_history = np.empty((nt + 1, self.N)) # table for all computed p, cell centers
        u_history = np.zeros((nt + 1, self.N + 1)) # table for all computed u, cell faces
        p_history[0] = p
        u_history[0, 1:] = u # 1: to start from column 1 ignoring u^0 so that it becomes 0 

        # Looping of leapfrog
        for n in range(nt):     # n = 0, 1, ...., nt-1
            p = p + dt * (self.Gp @ u)  # p^(n+1)
            u = u + dt * (self.Gu @ p) # u^(n+3/2)
            p_history[n + 1] = p 
            u_history[n + 1, 1:] = u

        # Physical time logging
        t_p = np.arange(nt+1) * dt # 0, dt, 2dt, ...
        t_u = t_p + 0.5 * dt  # dt/2, 3dt/2, ...
        return t_p, t_u, u_history, p_history

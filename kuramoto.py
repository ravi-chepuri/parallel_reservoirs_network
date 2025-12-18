import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import colormaps


def construct_frequency_assortative_network(
    N: int,
    d: int,
    delta: float = 0.8,
    gamma: float = 5.0,
    rng: np.random.Generator | None = None,
    max_restarts: int = 10,
    max_tries_per_restart: int = 200_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construct a frequency-assortative Kuramoto network as described in the paper.

    Parameters
    ----------
    N : int
        Number of oscillators (nodes).
    d : int
        Desired (regular) degree of each node. Must satisfy 0 <= d < N and N * d is even.
    delta : float, optional
        Parameter δ in
            p_ij = δ^γ / (δ^γ + |ω_i - ω_j|^γ)
        controlling the range of frequency assortativity.
    gamma : float, optional
        Exponent γ in the definition of p_ij above.
    rng : np.random.Generator, optional
        NumPy random number generator for reproducibility. If None, use default.
    max_restarts : int, optional
        Maximum number of times to restart the whole graph construction
        if we get stuck before achieving the required degree sequence.
    max_tries_per_restart : int, optional
        Maximum number of edge-attempts per restart before giving up and
        restarting the adjacency matrix from scratch.

    Returns
    -------
    omega : np.ndarray, shape (N,)
        Natural frequencies ω_i, sampled i.i.d. from Uniform(-π/2, π/2).
    A : np.ndarray, shape (N, N)
        Symmetric adjacency matrix with entries A[i, j] in {0, 1} and
        degree(A[i, :]) = d for all i.

    Raises
    ------
    ValueError
        If the requested (N, d) is not graphical (N * d must be even) or
        if d is not in [0, N-1].
    RuntimeError
        If a regular graph with the desired properties could not be constructed
        after `max_restarts` attempts.
    """
    if rng is None:
        rng = np.random.default_rng()

    if d < 0 or d >= N:
        raise ValueError(f"d must satisfy 0 <= d < N, got d={d}, N={N}")
    if (N * d) % 2 != 0:
        raise ValueError(
            f"The degree sequence is not graphical: N * d must be even, got N*d={N*d}"
        )

    # Sample natural frequencies ω_i ~ Uniform(-π/2, π/2)
    omega = rng.uniform(-np.pi / 2, np.pi / 2, size=N)

    # Precompute δ^γ for efficiency
    delta_gamma = delta**gamma

    def p_ij(i: int, j: int) -> float:
        """Frequency-assortative link probability between nodes i and j."""
        dw = abs(omega[i] - omega[j])
        return delta_gamma / (delta_gamma + (dw**gamma))

    for restart in range(max_restarts):
        # Initialize empty adjacency and degree counts
        A = np.zeros((N, N), dtype=int)
        deg = np.zeros(N, dtype=int)
        tries = 0

        # Keep trying to add edges until all nodes reach degree d
        while np.any(deg < d) and tries < max_tries_per_restart:
            tries += 1

            # Choose a node i that still needs edges
            need_edges = np.where(deg < d)[0]
            if need_edges.size == 0:
                break
            i = rng.choice(need_edges)

            # Candidate nodes j: not i, not already connected to i, and also need edges
            candidates = np.where(
                (deg < d) &
                (np.arange(N) != i) &
                (A[i] == 0)
            )[0]

            if candidates.size == 0:
                # This i has no available partners; try a different i in the next loop
                continue

            j = rng.choice(candidates)

            # With probability p_ij, add the edge (i, j)
            if rng.random() < p_ij(i, j):
                A[i, j] = 1
                A[j, i] = 1
                deg[i] += 1
                deg[j] += 1

        if np.all(deg == d):
            # Successfully built a d-regular frequency-assortative graph
            return omega, A

        # Otherwise, restart from scratch
        # (could be stuck in a configuration where remaining degree
        #  constraints are impossible under the stochastic rule)
        # Loop repeats until max_restarts

    raise RuntimeError(
        f"Failed to construct a d-regular frequency-assortative graph "
        f"after {max_restarts} restarts. Try increasing max_tries_per_restart "
        f"or adjusting (delta, gamma, d, N)."
    )

def visualize_network(omega, A, fname=None):
    """Visualize a frequency-assortative Kuramoto graph.
    Node color = natural freq ω_i
    """
    N = len(omega)

    # Build networkx graph
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] == 1:
                G.add_edge(i, j)

    # Normalize frequencies to [0, 1]
    w_min, w_mid, w_max = -np.pi/2, 0.0, np.pi/2
    w_norm = (omega - w_min) / (w_max - w_min)

    # Colormap
    cmap = colormaps.get_cmap("RdYlGn")
    node_colors = cmap(w_norm)

    fig, ax = plt.subplots(figsize=(7, 6))
    pos = nx.spring_layout(G, seed=1)

    nx.draw(
        G,
        pos=pos,
        ax=ax,
        node_color=node_colors,
        node_size=150,
        edge_color="gray",
        font_size=7,
        with_labels=True,
    )

    # ScalarMappable for colorbar
    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(vmin=w_min, vmax=w_max)
    )
    sm.set_array([])

    # Create colorbar with custom ticks
    cbar = fig.colorbar(sm, ax=ax, shrink=0.8)
    cbar.set_label("Natural Frequency ω")

    # Explicit tick locations + labels
    cbar.set_ticks([w_min, w_mid, w_max])
    cbar.set_ticklabels([
        r"$-\pi/2$",
        r"$0$",
        r"$+\pi/2$"
    ])

    ax.set_title("Frequency-Assortative Kuramoto Network (node color = ω)")
    ax.axis("off")

    if fname:
        plt.savefig(fname)
    else:
        plt.show()


def simulate_kuramoto_network(
    omega: np.ndarray,
    A: np.ndarray,
    K: float,
    dt: float,
    num_steps: int,
    theta0: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Simulate the Kuramoto model on a given network using Euler's method.

    Parameters
    ----------
    omega : np.ndarray, shape (N,)
        Natural frequencies of the oscillators.
    A : np.ndarray, shape (N, N)
        Adjacency matrix of the network. A[i, j] is the coupling from j to i.
        Typically symmetric for an undirected network, with zeros on the diagonal.
    K : float
        Coupling strength.
    dt : float
        Time step for Euler integration.
    num_steps : int
        Number of time steps to simulate. The returned trajectory will have
        shape (num_steps, N).
    theta0 : np.ndarray, shape (N,), optional
        Initial phases. If None, they are sampled uniformly from [0, 2π).
    rng : np.random.Generator, optional
        Random number generator for reproducible initialization. If None,
        uses np.random.default_rng().

    Returns
    -------
    thetas : np.ndarray, shape (num_steps, N)
        Phase of each oscillator at each time step. Row t is time t*dt, column i is oscillator i.
    """
    if rng is None:
        rng = np.random.default_rng()

    omega = np.asarray(omega, dtype=float)
    A = np.asarray(A, dtype=float)

    N = omega.shape[0]
    if A.shape != (N, N):
        raise ValueError(f"Adjacency matrix must be {N}x{N}, got {A.shape}")

    # Initialize phases
    if theta0 is None:
        theta0 = 2.0 * np.pi * rng.random(N)
    else:
        theta0 = np.asarray(theta0, dtype=float)
        if theta0.shape != (N,):
            raise ValueError(f"theta0 must have shape ({N},), got {theta0.shape}")

    # Trajectory: (time, node)
    thetas = np.zeros((num_steps, N), dtype=float)
    thetas[0] = theta0

    for n in range(1, num_steps):
        theta_curr = thetas[n - 1]

        # Pairwise differences θ_j - θ_i in one shot:
        # diff[i, j] = θ_j - θ_i
        diff = theta_curr[None, :] - theta_curr[:, None]

        # Coupling term: sum_j A_ij * sin(θ_j - θ_i)
        coupling = (A * np.sin(diff)).sum(axis=1)

        # Euler step
        dtheta_dt = omega + K * coupling
        thetas[n] = theta_curr + dt * dtheta_dt

    return thetas


def compute_order_parameter(thetas: np.ndarray) -> np.ndarray:
    """
    Compute the Kuramoto order parameter R(t) for an array of phases.

    Parameters
    ----------
    thetas : np.ndarray, shape (T, N)
        thetas[t, i] is the phase of oscillator i at time t.

    Returns
    -------
    R : np.ndarray, shape (T,)
        Order parameter magnitude R(t) at each timestep.
    """
    # complex order parameter over oscillators
    z = np.exp(1j * thetas)      # shape (T, N)
    Z = np.mean(z, axis=1)       # shape (T,)
    return np.abs(Z)


def plot_order_parameter(R: np.ndarray, dt: float, ax=None, fname=None):
    """
    Plot the Kuramoto order parameter over time.

    Parameters
    ----------
    R : np.ndarray, shape (T,)
        Order parameter time series.
    dt : float
        Integration timestep, used to create time axis.
    ax : matplotlib.axes.Axes, optional
        Plot into an existing axes. If None, a new figure is created.
    """
    T = len(R)
    t = np.arange(T) * dt

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(t, R, lw=2)
    ax.set_xlabel("Time")
    ax.set_ylabel("Order Parameter R")
    ax.set_title("Kuramoto Order Parameter Over Time")
    ax.grid(True)

    if fname:
        plt.savefig(fname)
    else:
        plt.show()




if __name__ == "__main__":

    N = 50
    d = 3
    delta = 0.8
    gamma = 5.0

    omega, A = construct_frequency_assortative_network(N, d, delta, gamma)
    visualize_network(omega, A, 'freq_assortative_network.png')

    K = 0.5
    dt = 0.01
    num_steps = 10000

    thetas = simulate_kuramoto_network(omega, A, K, dt, num_steps)
    print(thetas[:10, 24])

    R = compute_order_parameter(thetas)
    plot_order_parameter(R, dt=0.01, fname='order_param.png')

    np.save('kuramoto_trajectory', thetas)

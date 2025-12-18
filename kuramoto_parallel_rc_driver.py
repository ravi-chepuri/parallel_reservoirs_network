"""
kuramoto_parallel_rc_driver.py

Parallel RC prediction for a frequency-assortative Kuramoto trajectory.

Run under MPI, e.g.:
    mpiexec -n 4 python kuramoto_parallel_rc_driver.py
"""

from mpi4py import rc
rc.finalize = False

from mpi4py import MPI
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.special import expit as sigmoid

import rc
from parallel_network_rc import ParallelNetworkRC
from kuramoto import (
    construct_frequency_assortative_network,
    simulate_kuramoto_network,
)

# ----------------------------------------------------------------------
# Helpers: representation, interaction graph, W_in, order parameter, etc.
# ----------------------------------------------------------------------


def _build_interaction_network_from_adjacency(adj: np.ndarray) -> nx.DiGraph:
    """
    Build a directed interaction network from a Kuramoto adjacency matrix A_ij.

    For Kuramoto, A_ij = 1 means j influences i (edge j -> i).
    """
    adj = np.asarray(adj)
    N = adj.shape[0]
    G = nx.DiGraph()
    G.add_nodes_from(range(N))

    rows, cols = np.nonzero(adj)
    for i, j in zip(rows, cols):
        # j influences i
        G.add_edge(int(j), int(i))

    return G


def _equal_node_partition(num_nodes: int, num_reservoirs: int) -> list[np.ndarray]:
    """
    Split node indices {0,..,num_nodes-1} into num_reservoirs roughly equal chunks.
    One chunk per MPI rank / reservoir.
    """
    if num_reservoirs > num_nodes:
        raise ValueError(
            f"num_reservoirs ({num_reservoirs}) > num_nodes ({num_nodes}); "
            "need at most one reservoir per node."
        )
    indices = np.arange(num_nodes)
    splits = np.array_split(indices, num_reservoirs)
    return [s.astype(int) for s in splits]


def _compute_input_nodes(G: nx.DiGraph, node_partition: list[np.ndarray]) -> list[np.ndarray]:
    """
    For each reservoir's target node set, compute its input node set:
    nodes it predicts + their predecessors in the interaction network.
    """
    out = []
    for nodes in node_partition:
        neigh = set(int(n) for n in nodes)
        for n in nodes:
            for u in G.predecessors(int(n)):
                neigh.add(int(u))
        out.append(np.array(sorted(neigh), dtype=int))
    return out


def _make_balanced_W_in(
    num_res_units: int,
    num_inputs: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Construct W_in with shape (num_res_units, num_inputs) such that:

    - Each reservoir unit receives exactly ONE input (one non-zero per row).
    - Each input channel is used as evenly as possible:
        #uses per input differ by at most 1.
    - Non-zero entries are drawn from Uniform[-sigma, sigma].

    This approximates the scheme where each of the N_tot_in inputs connects to
    N_r / N_tot_in reservoir units (when divisible).
    """
    # how many times each input will be used
    base = num_res_units // num_inputs
    extra = num_res_units % num_inputs
    counts = np.full(num_inputs, base, dtype=int)
    counts[:extra] += 1  # first `extra` inputs get one extra unit

    # Build list of input indices, length = num_res_units
    input_indices = np.concatenate([
        np.full(c, i, dtype=int) for i, c in enumerate(counts)
    ])
    rng.shuffle(input_indices)

    W_in = np.zeros((num_res_units, num_inputs), dtype=float)
    for row, col in enumerate(input_indices):
        W_in[row, col] = rng.uniform(-sigma, sigma)

    return W_in


def _thetas_to_sin_cos(thetas: np.ndarray) -> np.ndarray:
    """
    Convert phases θ(t,i) to sin/cos representation:

        u[t, i, 0] = sin θ_i(t)
        u[t, i, 1] = cos θ_i(t)

    Parameters
    ----------
    thetas : (T, N) array

    Returns
    -------
    u : (T, N, 2) array
    """
    thetas = np.asarray(thetas)
    return np.stack((np.sin(thetas), np.cos(thetas)), axis=-1)


def _compute_order_parameter(thetas: np.ndarray) -> np.ndarray:
    """
    Compute Kuramoto order parameter R(t) from phases θ(t,i).

    Parameters
    ----------
    thetas : (T, N)

    Returns
    -------
    R : (T,)
        R(t) = | (1/N) sum_j exp(i θ_j) |
    """
    z = np.exp(1j * thetas)      # (T, N)
    Z = np.mean(z, axis=1)       # (T,)
    return np.abs(Z)


# ----------------------------------------------------------------------
# Core function: train + closed-loop forecast
# ----------------------------------------------------------------------


def parallel_kuramoto_rc_forecast(
    thetas_train: np.ndarray,
    adjacency: np.ndarray,
    forecast_steps: int,
    *,
    N_res: int = 500,
    res_degree: float = 10.0,
    res_radius: float = 0.9,
    leakage: float = 1.0,
    bias: float = 0.0,
    sigma_in: float = 1.0,
    discard_transient_length: int = 1000,
    beta: float = 1e-8,
    lts_trim_frac=None,
    lts_max_iter: int = 10,
    activation_func=np.tanh,
    random_seed: int = 1234,
) -> np.ndarray | None:
    """
    Train a parallel network of reservoir computers on a Kuramoto trajectory and
    produce a closed-loop forecast.

    This MUST be run under MPI (mpiexec / srun). One reservoir per MPI rank.

    Parameters
    ----------
    thetas_train : (T_train, N_nodes)
        Training Kuramoto phases θ_i(t).
    adjacency : (N_nodes, N_nodes)
        Kuramoto adjacency matrix A_ij (1 if j couples into i, 0 otherwise).
    forecast_steps : int
        Number of closed-loop forecast steps to generate.
    N_res : int
        Number of reservoir units per reservoir (same on all ranks).
    res_degree : float
        Average degree for Erdős–Rényi reservoir graph.
    res_radius : float
        Spectral radius for reservoir graph rescaling.
    leakage : float
        Reservoir leakage parameter (0 < leakage <= 1).
    bias : float or array
        Bias passed to RC.
    sigma_in : float
        Input scaling σ for W_in; nonzero entries are in [-σ, σ].
    discard_transient_length : int
        Number of initial timesteps to discard for training.
    beta : float
        Ridge regularization strength.
    lts_trim_frac, lts_max_iter :
        Parameters for optional least-trimmed-squares fitting. If lts_trim_frac is
        None, standard ridge is used.
    activation_func :
        Reservoir activation function, default tanh.
    random_seed : int
        Seed for RNG used to construct W_in and reservoirs.

    Returns
    -------
    theta_forecast : (forecast_steps, N_nodes) or None
        Closed-loop forecast phases, only on rank 0.
        On non-root ranks, returns None.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    root = 0

    thetas_train = np.asarray(thetas_train)
    adjacency = np.asarray(adjacency)
    T_train, num_nodes = thetas_train.shape

    # All ranks: build interaction network from adjacency
    G = _build_interaction_network_from_adjacency(adjacency)

    # One reservoir per rank
    num_reservoirs = size
    node_partition = _equal_node_partition(num_nodes, num_reservoirs)
    channels_per_node = 2  # [sin θ, cos θ]

    # Input nodes for each reservoir (targets + predecessors)
    node_part_and_nei = _compute_input_nodes(G, node_partition)

    # Build reservoir matrices A_r and input matrices W_in_r
    As = []
    W_ins = []
    for r in range(num_reservoirs):
        rng = np.random.default_rng(random_seed + r)

        # Reservoir adjacency (internal)
        A_res = rc.erdos_renyi_reservoir(N_res, res_degree, res_radius)
        As.append(A_res)

        # Input nodes for reservoir r
        input_nodes_r = node_part_and_nei[r]
        N_osc_in = input_nodes_r.size
        N_tot_in = N_osc_in * channels_per_node  # 2 * N_osc_in

        W_in_r = _make_balanced_W_in(
            num_res_units=N_res,
            num_inputs=N_tot_in,
            sigma=sigma_in,
            rng=rng,
        )
        W_ins.append(W_in_r)

    # Build parallel model
    model = ParallelNetworkRC(
        interaction_network=G,
        As=As,
        W_ins=W_ins,
        bias=bias,
        comm=comm,
        partition=node_partition,
        channels_per_node=channels_per_node,
        leakage=leakage,
        activation_func=activation_func,
        n_steps_ahead=1,
        passthru=False,
        root=root,
    )

    # Prepare training data: (T_train, num_nodes, 2) with [sin θ, cos θ]
    train_data = _thetas_to_sin_cos(thetas_train)

    # Train (open loop)
    model.train_next_step_forecast(
        train_data=train_data,
        discard_transient_length=discard_transient_length,
        beta=beta,
        lts_trim_frac=lts_trim_frac,
        lts_max_iter=lts_max_iter,
        log_node_inputs=False,
    )

    # Closed-loop forecast
    model.make_closed_loop_forecast(forecast_steps=forecast_steps)

    if rank != root:
        return None

    # Root: convert closed-loop forecast (T_pred, num_nodes, 2) → phases
    u_forecast = model.closed_loop_test_forecast  # shape (T_pred, num_nodes, 2)
    sin_pred = u_forecast[..., 0]
    cos_pred = u_forecast[..., 1]
    theta_forecast = np.arctan2(sin_pred, cos_pred)  # (T_pred, num_nodes)

    return theta_forecast


# ----------------------------------------------------------------------
# Plotting: order parameters + valid prediction time
# ----------------------------------------------------------------------


def plot_order_parameters_with_valid_time(
    theta_true: np.ndarray,
    theta_pred: np.ndarray,
    dt: float,
    f_thresh: float,
    ax=None,
) -> float:
    """
    Plot order parameters R_true(t) and R_pred(t), and draw a vertical line
    at the valid prediction time where the normalized RMSE E(t) first exceeds
    threshold f_thresh.

    E(t) = ||u(t) - u_hat(t)|| / <||u(t)||^2>^{1/2},
    where u(t) stacks [sin θ_i(t), cos θ_i(t)] over all nodes.

    Parameters
    ----------
    theta_true : (T, N)
        Ground-truth phases over the forecast window.
    theta_pred : (T, N)
        RC-forecast phases over the same window.
    dt : float
        Timestep size.
    f_thresh : float
        Threshold 0 < f < 1 for valid prediction time.
    ax : matplotlib.axes.Axes, optional
        Axis to plot on. If None, a new figure is created.

    Returns
    -------
    t_valid : float
        Valid prediction time (in the same units as dt).
    """
    theta_true = np.asarray(theta_true)
    theta_pred = np.asarray(theta_pred)

    if theta_true.shape != theta_pred.shape:
        raise ValueError(
            f"theta_true.shape={theta_true.shape} and "
            f"theta_pred.shape={theta_pred.shape} must match."
        )

    T, N = theta_true.shape
    t_axis = np.arange(T) * dt

    # Order parameters
    R_true = _compute_order_parameter(theta_true)
    R_pred = _compute_order_parameter(theta_pred)

    # Build u(t) = [sin θ_i, cos θ_i] and compute normalized RMSE E(t)
    u_true = _thetas_to_sin_cos(theta_true)   # (T, N, 2)
    u_pred = _thetas_to_sin_cos(theta_pred)   # (T, N, 2)

    u_true_flat = u_true.reshape(T, -1)  # (T, 2N)
    u_pred_flat = u_pred.reshape(T, -1)  # (T, 2N)

    # Numerator: instantaneous error norm
    err = np.linalg.norm(u_true_flat - u_pred_flat, axis=1)  # (T,)

    # Denominator: sqrt( < ||u(t)||^2 > ), time average over truth
    u_true_sqnorm = np.sum(u_true_flat**2, axis=1)  # (T,)
    denom = np.sqrt(np.mean(u_true_sqnorm))

    E = err / denom

    # Find first time where E(t) > f_thresh
    above = E > f_thresh
    if np.any(above):
        first_idx = int(np.argmax(above))
    else:
        first_idx = T - 1  # never exceeds threshold; valid until last point

    t_valid = t_axis[first_idx]

    # Plot
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(t_axis, R_true, label="R_true", linewidth=2)
    ax.plot(t_axis, R_pred, label="R_pred", linewidth=2, linestyle="--")

    ax.axvline(t_valid, color="k", linestyle=":", linewidth=2, label="valid prediction time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Order parameter R(t)")
    ax.set_title(f"Order parameters and valid prediction time (f = {f_thresh:.3f})")
    ax.grid(True)
    ax.legend()

    return t_valid


# ----------------------------------------------------------------------
# Main script: build Kuramoto system, simulate, train RC, plot
# ----------------------------------------------------------------------

if __name__ == "__main__":

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # -----------------------------
    # 1. Build Kuramoto system
    # -----------------------------
    N = 50
    d = 3
    delta = 0.8
    gamma_param = 5.0

    K = 0.5
    dt = 0.1
    T_total = 12000
    T_train = 8000
    T_pred = 2000

    if T_train + T_pred > T_total:
        raise ValueError("T_total must be >= T_train + T_pred")

    if rank == 0:

        rng = np.random.default_rng(123)

        omega, A = construct_frequency_assortative_network(
            N=N,
            d=d,
            delta=delta,
            gamma=gamma_param,
            rng=rng,
        )

        thetas = simulate_kuramoto_network(
            omega=omega,
            A=A,
            K=K,
            dt=dt,
            num_steps=T_total,
            rng=rng,
        )

        # Make sure they are contiguous and dtypes are what you expect
        omega  = np.ascontiguousarray(omega,  dtype=np.float64)
        A      = np.ascontiguousarray(A,      dtype=np.int32)   # or float64, but be consistent
        thetas = np.ascontiguousarray(thetas, dtype=np.float64)

    else:
        # Allocate receive buffers with the same shapes & dtypes
        omega  = np.empty(N,           dtype=np.float64)
        A      = np.empty((N, N),      dtype=np.int32)          # must match above
        thetas = np.empty((T_total, N), dtype=np.float64)

    # Broadcast raw buffers (capital Bcast = MPI-level broadcast)
    comm.Bcast(omega,  root=0)
    comm.Bcast(A,      root=0)
    comm.Bcast(thetas, root=0)

    # Split into training and forecast ground truth
    thetas_train = thetas[:T_train]
    thetas_true_future = thetas[T_train:T_train + T_pred]

    # -----------------------------
    # 2. Parallel RC forecast
    # -----------------------------
    theta_pred = parallel_kuramoto_rc_forecast(
        thetas_train=thetas_train,
        adjacency=A,
        forecast_steps=T_pred,
        N_res=200,
        res_degree=3.,
        res_radius=0.9,
        leakage=0.9,
        bias=0.0,
        sigma_in=0.6,
        discard_transient_length=1000,
        beta=1e-9,
        lts_trim_frac=None,
        lts_max_iter=10,
        activation_func=np.tanh,
        random_seed=42,
    )

    # -----------------------------
    # 3. Plot order parameters + valid prediction time (rank 0)
    # -----------------------------
    if rank == 0:
        if theta_pred is None:
            raise RuntimeError("Root rank did not receive a forecast.")

        fig, ax = plt.subplots(figsize=(8, 4))
        f_thresh = 0.1  # example threshold 0 < f < 1
        t_valid = plot_order_parameters_with_valid_time(
            theta_true=thetas_true_future,
            theta_pred=theta_pred,
            dt=dt,
            f_thresh=f_thresh,
            ax=ax,
        )
        print(f"Valid prediction time (f={f_thresh}): {t_valid:.3f}")

        plt.tight_layout()
        plt.savefig("kuramoto_parallel_rc_order_params.png", dpi=150)
        plt.close(fig)

        # Optionally save raw arrays
        np.save("kuramoto_thetas_train.npy", thetas_train)
        np.save("kuramoto_thetas_true_future.npy", thetas_true_future)
        np.save("kuramoto_theta_pred_rc.npy", theta_pred)

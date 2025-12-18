import sys
from mpi4py import MPI
import numpy as np
import networkx as nx
from scipy.special import expit as sigmoid

import rc


class ParallelNetworkRC(rc.RC):

    def __init__(
        self,
        interaction_network: nx.DiGraph,
        As: list[np.ndarray],
        W_ins: list[np.ndarray],
        bias,
        comm: MPI.Comm,
        partition: list[np.ndarray],
        leakage=1.0,
        activation_func=sigmoid,
        n_steps_ahead=1,
        passthru=False,
        root=0,
    ):
        # ----------------- MPI handle (exclusion of unneeded processes must happen before construction) -----------------
        assert comm is not None, "Must supply MPI communicator"
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.root = root

        # ------------------ Partition checks ------------------
        assert partition is not None and len(partition) > 0, "partition must be provided"
        num_reservoirs = len(partition)

        assert self.size == num_reservoirs, (
            f"Communicator has {self.size} processes "
            f"but partition has {num_reservoirs} reservoirs"
        )

        # Flatten partition, check disjointness and coverage
        flat = np.concatenate(partition)
        assert flat.size == len(np.unique(flat)), "partition subsets overlap (not disjoint)"

        # require graph labels to be 0..d_total-1
        d_total = interaction_network.number_of_nodes()
        assert set(flat.tolist()) <= set(range(d_total)), \
            "partition assigns a channel not present in graph"

        # ------------------ Compute partition_and_neighbors ------------------
        partition_and_neighbors = []
        for chs in partition:
            nodes = set(int(c) for c in chs)
            for c in chs:
                for u in interaction_network.predecessors(int(c)):
                    nodes.add(int(u))
            arr = np.array(sorted(nodes), dtype=int)
            partition_and_neighbors.append(arr)

        self.partition = partition
        self.partition_and_neighbors = partition_and_neighbors

        # ------------------ Per-rank local channels ------------------
        self.input_channels  = partition_and_neighbors[self.rank]
        self.target_channels = partition[self.rank]
        self.d_input  = self.input_channels.size
        self.d_target = self.target_channels.size

        # Sanity
        assert np.all(np.isin(self.target_channels, self.input_channels)), \
            "target channels must be subset of input channels"

        # ------------------ Reservoir matrices ------------------
        A    = As[self.rank]
        W_in = W_ins[self.rank]

        super().__init__(
            A, W_in, bias,
            leakage=leakage,
            activation_func=activation_func,
            n_steps_ahead=n_steps_ahead,
            passthru=passthru,
        )

        # ------------------ Precompute communication pattern ------------------
        self._compute_comm_pattern()

        # For Gatherv later
        self._d_list = [tg.size for tg in self.partition]
        self._d_total = sum(self._d_list)

        self.root = root
        self._base_tag = 1000

        self.check_consistency()


    def _compute_comm_pattern(self):
        """
        Precompute:
        - which of my targets each other rank needs (send_specs)
        - which remote targets I require for my inputs (recv_specs)
        - mapping of local self inputs
        """
        rank = self.rank
        size = self.size

        local_target = self.target_channels
        local_input  = self.input_channels

        partitions   = self.partition
        part_and_nei = self.partition_and_neighbors

        # maps channel → index in local arrays
        target_index = {ch: i for i, ch in enumerate(local_target)}
        input_index  = {ch: i for i, ch in enumerate(local_input)}

        # ------------- own input slots that are supplied by our own outputs -------------
        mask_self = np.isin(local_input, local_target)
        self.self_input_positions = np.nonzero(mask_self)[0]
        self.self_input_target_idx = np.array(
            [target_index[ch] for ch in local_input[self.self_input_positions]],
            dtype=int
        )

        # ------------------- who we send to -------------------
        send_specs = []
        for dest in range(size):
            if dest == rank: continue
            # channels in local_target that dest needs for input
            common = np.intersect1d(local_target, part_and_nei[dest])
            if common.size > 0:
                send_idx = np.array([target_index[ch] for ch in common], dtype=int)
                send_specs.append((dest, send_idx, common))
        self.send_specs = send_specs

        # ------------------- who we receive from -------------------
        recv_specs = []
        for src in range(size):
            if src == rank: continue
            common = np.intersect1d(partitions[src], local_input)
            if common.size > 0:
                recv_idx = np.array([input_index[ch] for ch in common], dtype=int)
                recv_specs.append((src, recv_idx, common))
        self.recv_specs = recv_specs



    def _gather_local_forecast(self, local_forecast: np.ndarray):
        """
        Gather per-rank forecasts (T, d_target_rank) into a global (T, d_total)
        forecast on root. Columns are ordered by global channel index.
        """
        comm = self.comm
        rank = self.rank
        root = self.root

        T, d_local = local_forecast.shape

        d_list  = self._d_list
        d_total = self._d_total

        # sanity check: our local width should match our partition size
        assert d_local == d_list[rank], (
            f"Local forecast width {d_local} does not match "
            f"partition size {d_list[rank]} on rank {rank}"
        )

        sendbuf = local_forecast.ravel()
        mpi_dtype = MPI._typedict[sendbuf.dtype.char]

        if rank == root:
            recvcounts = [T * d for d in d_list]
            displs = np.zeros(len(d_list), dtype='i')
            displs[1:] = np.cumsum(recvcounts[:-1])
            recvbuf = np.empty(T * d_total, dtype=sendbuf.dtype)
        else:
            recvcounts = None
            displs = None
            recvbuf = None

        comm.Gatherv(
            [sendbuf, mpi_dtype],
            [recvbuf, recvcounts, displs, mpi_dtype],
            root=root,
        )

        if rank != root:
            return None

        recvbuf = recvbuf.reshape(T, d_total)
        channel_order = np.concatenate(self.partition)  # e.g. [2,4,5,0,1,3]

        global_forecast = np.empty((T, d_total), dtype=recvbuf.dtype)
        global_forecast[:, channel_order] = recvbuf

        return global_forecast


    def train_next_step_forecast(self, train_data, discard_transient_length=1000, beta=1e-8,
                                 lts_trim_frac=None, lts_max_iter=10,
                                 log_node_inputs=False):
        
        n = self.n_steps_ahead
        comm = self.comm; rank = self.rank; root = self.root
        
        train_data_input_channels  = train_data[:, self.input_channels]
        train_data_target_channels = train_data[:, self.target_channels]

        T_train = train_data_input_channels.shape[0]
        assert T_train > discard_transient_length + n, "Need T_train > discard_transient_length + n."

        self._run_open_loop(train_data_input_channels, log_node_inputs=log_node_inputs)

        features_for_fit = self.train_res_states[discard_transient_length:-n]
        if self.passthru:
            features_for_fit = np.hstack((features_for_fit, train_data_input_channels[discard_transient_length:-n]))
        targets_for_fit = train_data_target_channels[discard_transient_length+n:]

        if self.passthru:
            passthru_identity = (self.target_channels[:, None] == self.input_channels[None, :]).astype(int)
            prior = np.hstack((np.zeros((self.d_target, self.N)), passthru_identity))  # identity prior for passthru
        else:
            prior = np.zeros((self.d_target, self.N))

        if lts_trim_frac:
            self.W_out, trims = rc._fit_output_weights_lts(features_for_fit, targets_for_fit, beta=beta, prior=prior,
                                                    trim_frac=lts_trim_frac, max_iter=lts_max_iter)
            self.trims = np.concatenate([np.zeros(discard_transient_length, dtype=bool), 
                                         trims, 
                                         np.zeros(n, dtype=bool)])
        else:
            self.W_out = rc._fit_output_weights(features_for_fit, targets_for_fit, beta=beta, prior=prior)

        features = np.hstack((self.train_res_states, train_data_input_channels)) if self.passthru else self.train_res_states
        features = np.vstack((np.full((n, features.shape[1]), np.nan), features[:-n]))
        self.local_open_loop_train_forecast = features @ self.W_out.T

        # gather open-loop forecast into single array on root (0th) process
        global_forecast = self._gather_local_forecast(self.local_open_loop_train_forecast)
        if self.rank == self.root:
            self.open_loop_train_forecast = global_forecast


    def make_closed_loop_forecast(self, forecast_steps):
        """
        Closed-loop prediction for the parallel network RC.
        """
        comm = self.comm; rank = self.rank; root = self.root

        n = self.n_steps_ahead

        # Buffers of previous reservoir states and inputs.
        res_state_buffer = self.train_res_states[-n:].copy()       # (n, N)
        data_buffer = self.train_data[-n:].copy() if self.passthru else None  # (n, d_input) or None

        # Local closed-loop forecast for this rank's target channels
        self.local_closed_loop_test_forecast = np.zeros(
            (forecast_steps, self.d_target),
            dtype=float
        )

        # Shorthand for precomputed pattern
        self_input_positions   = self.self_input_positions
        self_input_target_idx  = self.self_input_target_idx
        send_specs             = self.send_specs
        recv_specs             = self.recv_specs
        base_tag               = self._base_tag

        # --- Time stepping loop ---
        for t in range(forecast_steps):

            # 1) Local prediction for this timestep (target_channels on this rank)
            features = np.concatenate((res_state_buffer[0], data_buffer[0])) if self.passthru else res_state_buffer[0]
            local_outputs = self.W_out @ features  # shape (d_target,)
            self.local_closed_loop_test_forecast[t] = local_outputs

            # 2) Build full input vector u_t over input_channels
            u_t = np.empty(self.d_input, dtype=local_outputs.dtype)

            # Fill in channels we own ourselves
            u_t[self_input_positions] = local_outputs[self_input_target_idx]

            # 3) Nonblocking communication for neighbor channels
            recv_reqs = []
            recv_bufs = {}   # src_rank -> (buffer, recv_idx_in_input)
            tag = base_tag + t

            # Post Irecv for all incoming neighbor predictions
            for (src, recv_idx, common) in recv_specs:
                buf = np.empty(common.size, dtype=local_outputs.dtype)
                req = comm.Irecv(buf, source=src, tag=tag)
                recv_reqs.append(req)
                recv_bufs[src] = (buf, recv_idx)

            # Post Isend for all outgoing predictions to neighbors
            send_reqs = []
            for (dest, send_idx, common) in send_specs:
                buf = local_outputs[send_idx].copy()  # contiguous buffer
                req = comm.Isend(buf, dest=dest, tag=tag)
                send_reqs.append(req)

            # Wait for all comms to complete
            if recv_reqs or send_reqs:
                MPI.Request.Waitall(recv_reqs + send_reqs)

            # 4) Fill in remote inputs from received buffers
            for src, (buf, recv_idx) in recv_bufs.items():
                u_t[recv_idx] = buf

            # 5) Update reservoir state using u_t as input
            prev_res_state = res_state_buffer[-1]
            res_state = (
                (1.0 - self.leakage) * prev_res_state
                + self.leakage * self.activation_func(
                    self.A @ prev_res_state
                    + self.W_in @ u_t
                    + self.bias
                )
            )

            # 6) Roll buffers forward
            res_state_buffer = np.vstack([res_state_buffer[1:], res_state])
            if self.passthru:
                data_buffer = np.vstack([data_buffer[1:], u_t])

        # --- Gather global closed-loop forecast on root ---
        global_forecast = self._gather_local_forecast(self.local_closed_loop_test_forecast)
        if rank == root:
            self.closed_loop_test_forecast = global_forecast


    def check_consistency(self):
        """
        Run consistency checks on partitions and communication pattern.

        - Each global channel appears in exactly one target partition.
        - Every input channel is owned by exactly one rank's target_channels.
        - send_specs and recv_specs are symmetric (for every send, there is a matching recv).
        """
        comm = self.comm
        rank = self.rank

        # Gather partition info on root
        local_targets = self.target_channels
        local_inputs  = self.input_channels

        all_targets = comm.gather(local_targets, root=0)
        all_inputs  = comm.gather(local_inputs,  root=0)

        if rank == 0:
            # Flatten
            flat_targets = np.concatenate(all_targets)
            flat_inputs  = np.concatenate(all_inputs)

            # 1) Targets form a disjoint partition of {0..d_total-1}
            d_total = flat_targets.size
            assert flat_targets.size == np.unique(flat_targets).size, \
                "Target partitions contain duplicate channels across ranks"

            expected = np.arange(d_total, dtype=flat_targets.dtype)
            assert np.array_equal(np.sort(flat_targets), expected), (
                "Targets must be a disjoint partition of {0..d_total-1}"
            )

            # 2) Every input channel is predicted by exactly one rank
            #    i.e. inputs ⊆ targets, and multiplicity matches
            uniq_targets, counts_targets = np.unique(flat_targets, return_counts=True)
            uniq_inputs,  counts_inputs  = np.unique(flat_inputs,  return_counts=True)

            # All inputs must be in targets
            assert np.all(np.isin(uniq_inputs, uniq_targets)), \
                "Some input channels are not present in any target_channels"

            # For each input channel, its target count must be exactly 1
            target_count_map = dict(zip(uniq_targets, counts_targets))
            for ch, cnt_in in zip(uniq_inputs, counts_inputs):
                assert target_count_map[ch] == 1, (
                    f"Channel {ch} appears in targets {target_count_map[ch]} times, "
                    "but is used as an input"
                )

        # 3) Check send_specs / recv_specs symmetry
        #    Build them into rank-local maps and allgather.
        #    Represent channels per (src, dest) pair as sorted arrays for comparison.

        send_map = {}
        for (dest, send_idx, common) in self.send_specs:
            send_map[(rank, dest)] = np.sort(common)

        recv_map = {}
        for (src, recv_idx, common) in self.recv_specs:
            recv_map[(src, rank)] = np.sort(common)

        all_send_maps = comm.gather(send_map, root=0)
        all_recv_maps = comm.gather(recv_map, root=0)

        if rank == 0:
            merged_send = {}
            merged_recv = {}
            for m in all_send_maps:
                merged_send.update(m)
            for m in all_recv_maps:
                merged_recv.update(m)

            # For every (src,dest) in sends, there should be a matching (src,dest) in recvs
            assert set(merged_send.keys()) == set(merged_recv.keys()), (
                "Mismatch between send and recv communication pairs"
            )

            for key in merged_send.keys():
                s = merged_send[key]
                r = merged_recv[key]
                assert np.array_equal(s, r), (
                    f"Channel mismatch between send and recv for pair {key}: "
                    f"send {s}, recv {r}"
                )

        # Optional barrier so all ranks wait for root's checks
        comm.Barrier()


# if __name__ == "__main__":

#     import matplotlib.pyplot as plt

#     # ==============================================================
#     # Example: 3 reservoirs forecasting dynamics on a directed network
#     # ==============================================================
#     # Channels: 0..5
#     #
#     # Directed interaction_network:
#     #   0 → 2, 1 → 2    (0 and 1 drive 2)
#     #   2 → 3           (2 drives 3)
#     #   3 → 4, 3 → 5    (3 drives 4 and 5)
#     #
#     # Reservoirs:
#     #   R0 predicts [0, 1]
#     #   R1 predicts [2, 3]
#     #   R2 predicts [4, 5]
#     #
#     # Each reservoir's inputs = its targets + all upstream (predecessor) nodes
#     # ==============================================================

#     # --- Build interaction network (global, same on all ranks) ---
#     interaction_network = nx.DiGraph()
#     interaction_network.add_nodes_from(range(6))
#     interaction_network.add_edges_from([
#         (0, 2), (1, 2),  # 0,1 → 2
#         (2, 3),          # 2 → 3
#         (3, 4), (3, 5),  # 3 → 4,5
#     ])

#     # --- Global partition: which channels each reservoir predicts ---
#     partition = [
#         np.array([0, 1]),  # R0
#         np.array([2, 3]),  # R1
#         np.array([4, 5]),  # R2
#     ]
#     num_reservoirs = len(partition)

#     # For sizing W_ins in this example, we mirror the class logic to compute
#     # partition_and_neighbors (targets + upstream neighbors)
#     def compute_partition_and_neighbors_from_graph(G: nx.DiGraph, partition):
#         partition_and_neighbors = []
#         for chans in partition:
#             nodes = set(int(c) for c in chans)
#             for c in chans:
#                 for u in G.predecessors(int(c)):
#                     nodes.add(int(u))
#             arr = np.array(sorted(nodes), dtype=int)
#             partition_and_neighbors.append(arr)
#         return partition_and_neighbors

#     partition_and_neighbors = compute_partition_and_neighbors_from_graph(
#         interaction_network, partition
#     )

#     # ==============================================================
#     # MPI SPLIT — IMPORTANT
#     # ==============================================================
#     world = MPI.COMM_WORLD
#     world_rank = world.Get_rank()
#     world_size = world.Get_size()

#     if world_size < num_reservoirs:
#         raise RuntimeError(
#             f"MPI world size {world_size} < required reservoirs {num_reservoirs}"
#         )

#     # Active ranks < num_reservoirs
#     color = 0 if world_rank < num_reservoirs else MPI.UNDEFINED
#     comm = world.Split(color, world_rank)

#     # Only active ranks participate in the parallel RC
#     if comm == MPI.COMM_NULL:
#         sys.exit(0)

#     rank = comm.Get_rank()
#     size = comm.Get_size()
#     root = 0   # gather target on rank 0

#     # ==============================================================
#     # Define local reservoir matrices
#     # For demonstration: tiny dense reservoirs with 5 internal nodes each
#     # ==============================================================
#     rng = np.random.default_rng(1234)

#     def random_reservoir_matrix(N, radius=0.9):
#         A = rng.uniform(-1, 1, size=(N, N))
#         vals = np.linalg.eigvals(A)
#         A /= np.max(np.abs(vals))
#         return radius * A

#     # One internal A per reservoir (5x5)
#     As = [random_reservoir_matrix(5) for _ in range(num_reservoirs)]

#     # Each reservoir sees d_input[r] channels → W_in[r] is (5, d_input[r])
#     W_ins = []
#     for inp in partition_and_neighbors:
#         W_ins.append(rng.uniform(-0.5, 0.5, size=(5, inp.size)))

#     bias = 0.1

#     # ==============================================================
#     # Construct model (new convention: pass interaction_network + partition)
#     # ==============================================================
#     model = ParallelNetworkRC(
#         interaction_network=interaction_network,
#         As=As,
#         W_ins=W_ins,
#         bias=bias,
#         comm=comm,
#         partition=partition,
#         leakage=0.4,
#         activation_func=sigmoid,
#         n_steps_ahead=1,
#         passthru=False,
#         root=root,
#     )

#     # ==============================================================
#     # Synthetic training data
#     # Example: sinusoidal ground truth for all 6 channels
#     # ==============================================================
#     T_train = 4000
#     t = np.linspace(0, 20 * np.pi, T_train)

#     global_train = np.vstack([
#         np.sin(0.3 * t + i) for i in range(6)
#     ]).T  # shape (T_train, 6)

#     # --------------------------------------------------------------
#     # Train (open-loop)
#     # --------------------------------------------------------------
#     model.train_next_step_forecast(
#         train_data=global_train,
#         discard_transient_length=200,
#         beta=1e-6,
#     )

#     # --------------------------------------------------------------
#     # Closed-loop forecast
#     # --------------------------------------------------------------
#     model.make_closed_loop_forecast(forecast_steps=2000)

#     if rank == root:
#         print("Closed-loop forecast shape:", model.closed_loop_test_forecast.shape)

#         # Save forecast
#         np.save("closed_loop_forecast.npy", model.closed_loop_test_forecast)

#         # --------------------------------------------------
#         # Plot train data followed by closed-loop continuation
#         # --------------------------------------------------
#         plt.figure(figsize=(10,5))

#         T_train = global_train.shape[0]
#         T_pred  = model.closed_loop_test_forecast.shape[0]
#         d_total = model.closed_loop_test_forecast.shape[1]

#         train_t = np.arange(T_train)
#         pred_t  = np.arange(T_train, T_train + T_pred)

#         # One color per channel (matplotlib cycle repeats if > 10 channels)
#         for ch in range(d_total):
#             color = f"C{ch % 10}"   # wrap after 10 if needed

#             # True training data
#             plt.plot(train_t, global_train[:, ch],
#                     color=color, alpha=0.6, label=f"ch {ch} (train)" if ch == 0 else None)

#             # Closed loop forecast
#             plt.plot(pred_t, model.closed_loop_test_forecast[:, ch],
#                     color=color, linestyle="--", label=f"ch {ch} (closed-loop)" if ch == 0 else None)

#         # Transition marker
#         plt.axvline(x=T_train, color="k", linestyle="--", linewidth=2)
#         plt.text(
#             T_train + 10,
#             0.95 * plt.ylim()[1],
#             "Closed-loop begins",
#             fontsize=9,
#             verticalalignment='top'
#         )

#         plt.title("Training vs Closed-Loop Prediction")
#         plt.xlabel("Time step")
#         plt.ylabel("Signal value")
#         plt.tight_layout()
#         plt.savefig("forecast_multicolor.png")
#         print("Saved forecast_multicolor.png")


#         print(model.closed_loop_test_forecast[:5])


if __name__ == "__main__":
    from mpi4py import MPI
    import numpy as np
    import networkx as nx
    import sys
    import matplotlib.pyplot as plt
    from scipy.special import expit as sigmoid

    # ==============================================================
    # Example: 3 reservoirs, 3 channels on a simple directed chain
    # ==============================================================
    # Channels: 0, 1, 2
    #
    # interaction_network:
    #   0 → 1 → 2
    #
    # Dynamics (ground truth):
    #   x0(t+1) = 0.99 x0(t)
    #   x1(t+1) = 0.95 x1(t) + 0.05 x0(t)
    #   x2(t+1) = 0.90 x2(t) + 0.10 x1(t)
    #
    # Reservoirs:
    #   R0 predicts [0]
    #   R1 predicts [1]
    #   R2 predicts [2]
    #
    # Each reservoir's inputs = its targets + all upstream neighbors.
    # ==============================================================

    # --- Build interaction network over 3 channels ---
    interaction_network = nx.DiGraph()
    interaction_network.add_nodes_from(range(3))
    interaction_network.add_edges_from([
        (0, 1),  # 0 → 1
        (1, 2),  # 1 → 2
    ])

    # --- Partition: which channels each reservoir predicts ---
    partition = [
        np.array([0]),  # R0 predicts channel 0
        np.array([1]),  # R1 predicts channel 1
        np.array([2]),  # R2 predicts channel 2
    ]
    num_reservoirs = len(partition)

    # Helper: compute partition_and_neighbors for sizing W_in
    def compute_partition_and_neighbors_from_graph(G: nx.DiGraph, partition):
        p_and_n = []
        for chans in partition:
            nodes = set(int(c) for c in chans)
            for c in chans:
                for u in G.predecessors(int(c)):
                    nodes.add(int(u))
            arr = np.array(sorted(nodes), dtype=int)
            p_and_n.append(arr)
        return p_and_n

    partition_and_neighbors = compute_partition_and_neighbors_from_graph(
        interaction_network, partition
    )

    # ==============================================================
    # MPI SPLIT
    # ==============================================================
    world = MPI.COMM_WORLD
    world_rank = world.Get_rank()
    world_size = world.Get_size()

    if world_size < num_reservoirs:
        raise RuntimeError(
            f"MPI world size {world_size} < required reservoirs {num_reservoirs}"
        )

    color = 0 if world_rank < num_reservoirs else MPI.UNDEFINED
    comm = world.Split(color, world_rank)

    if comm == MPI.COMM_NULL:
        sys.exit(0)

    rank = comm.Get_rank()
    size = comm.Get_size()
    root = 0

    # ==============================================================
    # Define local reservoir matrices (tiny dense reservoirs)
    # ==============================================================
    rng = np.random.default_rng(1234)

    def random_reservoir_matrix(N, radius=0.9):
        A = rng.uniform(-1, 1, size=(N, N))
        vals = np.linalg.eigvals(A)
        A /= np.max(np.abs(vals))
        return radius * A

    # One internal A per reservoir (say 10 internal nodes each for expressiveness)
    N_res = 10
    As = [random_reservoir_matrix(N_res) for _ in range(num_reservoirs)]

    # Each reservoir sees d_input[r] channels → W_in[r] is (N_res, d_input[r])
    W_ins = []
    for inp in partition_and_neighbors:
        W_ins.append(rng.uniform(-0.5, 0.5, size=(N_res, inp.size)))

    bias = 0.0

    # ==============================================================
    # Construct model using interaction_network + partition
    # ==============================================================
    model = ParallelNetworkRC(
        interaction_network=interaction_network,
        As=As,
        W_ins=W_ins,
        bias=bias,
        comm=comm,
        partition=partition,
        leakage=0.4,
        activation_func=sigmoid,
        n_steps_ahead=1,
        passthru=False,
        root=root,
    )

    # ==============================================================
    # Generate simple ground-truth linear dynamics
    # ==============================================================
    T_total = 3000
    T_train = 2000
    T_pred  = 800   # forecast length

    x = np.zeros((T_total, 3), dtype=float)
    x[0] = np.array([1.0, 0.5, -0.2])  # initial condition

    for t in range(T_total - 1):
        x0, x1, x2 = x[t]
        x[t+1, 0] = 0.99 * x0
        x[t+1, 1] = 0.95 * x1 + 0.05 * x0
        x[t+1, 2] = 0.90 * x2 + 0.10 * x1

    # Training data: first T_train steps
    global_train = x[:T_train]
    # True future for comparison
    true_future  = x[T_train:T_train + T_pred]

    # --------------------------------------------------------------
    # Train (open-loop)
    # --------------------------------------------------------------
    model.train_next_step_forecast(
        train_data=global_train,
        discard_transient_length=200,
        beta=1e-6,
    )

    # --------------------------------------------------------------
    # Closed-loop forecast
    # --------------------------------------------------------------
    model.make_closed_loop_forecast(forecast_steps=T_pred)

    if rank == root:
        forecast = model.closed_loop_test_forecast  # (T_pred, 3)
        print("Closed-loop forecast shape:", forecast.shape)
        np.save("closed_loop_forecast.npy", forecast)
        print("Saved closed_loop_forecast.npy")

        # Compute simple RMSE over forecast window
        mse = np.mean((forecast - true_future)**2, axis=0)
        rmse = np.sqrt(mse)
        print("Per-channel RMSE over forecast window:", rmse)

        # --------------------------------------------------
        # Plot: training truth + true future + RC forecast
        # --------------------------------------------------
        plt.figure(figsize=(10, 6))

        t_train = np.arange(T_train)
        t_future = np.arange(T_train, T_train + T_pred)

        d_total = forecast.shape[1]

        for ch in range(d_total):
            color = f"C{ch % 10}"

            # Training truth
            plt.plot(
                t_train, global_train[:, ch],
                color=color, alpha=0.7,
                label=f"ch {ch} (train)" if ch == 0 else None
            )

            # True future
            plt.plot(
                t_future, true_future[:, ch],
                color=color, linestyle="-", linewidth=1.5,
                label=f"ch {ch} (true future)" if ch == 0 else None
            )

            # RC closed-loop forecast
            plt.plot(
                t_future, forecast[:, ch],
                color=color, linestyle="--", linewidth=2,
                label=f"ch {ch} (RC forecast)" if ch == 0 else None
            )

        # Vertical line at train/forecast boundary
        plt.axvline(x=T_train, color="k", linestyle="--", linewidth=2)
        ymin, ymax = plt.ylim()
        plt.text(
            T_train + 5, ymax - 0.05*(ymax - ymin),
            "Closed-loop / forecast region",
            fontsize=9,
            verticalalignment="top"
        )

        plt.title("Simple Linear Chain: Training, True Future, RC Closed-Loop")
        plt.xlabel("Time step")
        plt.ylabel("Channel value")
        plt.tight_layout()
        plt.savefig("linear_chain_forecast.png")
        print("Saved linear_chain_forecast.png")

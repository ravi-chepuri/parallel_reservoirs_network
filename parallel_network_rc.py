import sys
from mpi4py import MPI
import numpy as np
import networkx as nx
from scipy.special import expit as sigmoid

import rc


class ParallelNetworkRC(rc.RC):
    """
    Parallel reservoir computing over a directed interaction network.

    interaction_network : nx.DiGraph
        Directed graph over *nodes* labeled 0..(num_nodes-1).
        An edge i -> j means node j depends on node i.
    As : list of np.ndarray
        Reservoir adjacency matrices, one per reservoir.
    W_ins : list of np.ndarray
        Input matrices, one per reservoir.
        For rank r with |input_nodes_r| = k and channels_per_node = C,
        W_ins[r].shape should be (N_res, k*C).
    bias : scalar or (N_res,)
        Bias for reservoir neurons, passed to rc.RC.
    comm : MPI.Comm
        Communicator containing exactly one rank per reservoir.
        The MPI split / filtering of unused ranks must be done outside.
    partition : list of np.ndarray
        Node-level partition. partition[r] is a 1D array of node indices
        that reservoir r is responsible for predicting.
    channels_per_node : int
        Number of channels/features per node.
        Training data must be of shape (T, num_nodes, channels_per_node).
    """

    def __init__(
        self,
        interaction_network: nx.DiGraph,
        As: list[np.ndarray],
        W_ins: list[np.ndarray],
        bias,
        comm: MPI.Comm,
        partition: list[np.ndarray],
        channels_per_node: int,
        leakage: float = 1.0,
        activation_func=np.tanh,
        n_steps_ahead: int = 1,
        passthru: bool = False,
        root: int = 0,
    ):
        # ----------------- MPI handle -----------------
        assert comm is not None, "Must supply MPI communicator"
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.root = root

        # ----------------- Basic attributes -----------------
        self.interaction_network = interaction_network
        self.channels_per_node = int(channels_per_node)
        assert self.channels_per_node >= 1, "channels_per_node must be >= 1"

        # ----------------- Partition over nodes -----------------
        assert partition is not None and len(partition) > 0, "partition must be provided"
        num_reservoirs = len(partition)
        assert self.size == num_reservoirs, (
            f"Communicator has {self.size} processes but partition has {num_reservoirs} reservoirs"
        )

        self.node_partition = [np.asarray(p, dtype=int) for p in partition]

        # Disjointness + coverage over nodes
        flat_nodes = np.concatenate(self.node_partition)
        assert flat_nodes.size == np.unique(flat_nodes).size, \
            "node_partition subsets overlap (not disjoint)"

        num_nodes = interaction_network.number_of_nodes()
        self.num_nodes = num_nodes
        assert set(flat_nodes.tolist()) <= set(range(num_nodes)), \
            "node_partition assigns a node not present in interaction_network"

        # Require coverage of all nodes: {0,..,num_nodes-1}
        assert np.array_equal(np.sort(flat_nodes), np.arange(num_nodes)), (
            "node_partition must be a disjoint partition of {0..num_nodes-1}"
        )

        # ----------------- Compute node-level neighbors -----------------
        node_partition_and_neighbors = []
        for nodes in self.node_partition:
            neigh = set(int(n) for n in nodes)
            for n in nodes:
                for u in interaction_network.predecessors(int(n)):
                    neigh.add(int(u))
            arr = np.array(sorted(neigh), dtype=int)
            node_partition_and_neighbors.append(arr)

        self.node_partition_and_neighbors = node_partition_and_neighbors

        # Local node sets for this rank
        self.target_nodes = self.node_partition[self.rank]                 # nodes we predict
        self.input_nodes  = self.node_partition_and_neighbors[self.rank]   # nodes we take as input

        self.num_target_nodes = self.target_nodes.size
        self.num_input_nodes  = self.input_nodes.size

        # ----------------- Check W_in shapes -----------------
        C = self.channels_per_node
        A    = As[self.rank]
        W_in = W_ins[self.rank]

        expected_d_input = self.num_input_nodes * C
        assert W_in.shape[0] == A.shape[0], "W_in and A must have same number of reservoir units"
        assert W_in.shape[1] == expected_d_input, (
            f"W_in[{self.rank}].shape[1] = {W_in.shape[1]} "
            f"but expected {expected_d_input} = num_input_nodes * channels_per_node"
        )

        self.d_input  = expected_d_input
        self.d_target = self.num_target_nodes * C

        # ----------------- Initialize base RC -----------------
        super().__init__(
            A, W_in, bias,
            leakage=leakage,
            activation_func=activation_func,
            n_steps_ahead=n_steps_ahead,
            passthru=passthru,
        )

        # ----------------- Precompute communication pattern -----------------
        self._compute_comm_pattern()

        # For Gatherv later (channel-level DOFs)
        self._d_list = [len(nodes) * C for nodes in self.node_partition]
        self._d_total = sum(self._d_list)  # = num_nodes * C

        self._base_tag = 1000

        # Sanity checks on communication
        self.check_consistency()

    # ----------------------------------------------------------------------
    # Communication pattern at node level
    # ----------------------------------------------------------------------
    def _compute_comm_pattern(self):
        """
        Precompute:
        - which of my target nodes each other rank needs (send_specs)
        - which remote targets I require for my input nodes (recv_specs)
        - mapping of local "self inputs" (inputs that come from my own nodes)
        """
        rank = self.rank
        size = self.size

        local_target_nodes = self.target_nodes   # (n_target_nodes,)
        local_input_nodes  = self.input_nodes    # (n_input_nodes,)

        node_partitions   = self.node_partition
        node_part_and_nei = self.node_partition_and_neighbors

        # maps node → index in local arrays
        target_index = {n: i for i, n in enumerate(local_target_nodes)}
        input_index  = {n: i for i, n in enumerate(local_input_nodes)}

        # --- input slots that correspond to our own target nodes ---
        mask_self = np.isin(local_input_nodes, local_target_nodes)
        self.self_input_positions_nodes = np.nonzero(mask_self)[0]
        self.self_input_target_idx_nodes = np.array(
            [target_index[n] for n in local_input_nodes[self.self_input_positions_nodes]],
            dtype=int,
        )

        # --- who we send to (in terms of nodes) ---
        send_specs = []  # list of (dest_rank, send_idx_nodes, common_nodes)
        for dest in range(size):
            if dest == rank:
                continue
            common = np.intersect1d(local_target_nodes, node_part_and_nei[dest])
            if common.size > 0:
                send_idx_nodes = np.array([target_index[n] for n in common], dtype=int)
                send_specs.append((dest, send_idx_nodes, common))
        self.send_specs = send_specs

        # --- who we receive from ---
        recv_specs = []  # list of (src_rank, recv_idx_nodes, common_nodes)
        for src in range(size):
            if src == rank:
                continue
            common = np.intersect1d(node_partitions[src], local_input_nodes)
            if common.size > 0:
                recv_idx_nodes = np.array([input_index[n] for n in common], dtype=int)
                recv_specs.append((src, recv_idx_nodes, common))
        self.recv_specs = recv_specs

    # ----------------------------------------------------------------------
    # Gathering forecasts (returns (T, num_nodes, C) on root)
    # ----------------------------------------------------------------------
    # def _gather_local_forecast(self, local_forecast_flat: np.ndarray):
    #     """
    #     Gather per-rank forecasts into a global tensor on root.

    #     Parameters
    #     ----------
    #     local_forecast_flat : array, shape (T, d_target_rank)
    #         Flattened over (target_nodes_rank, channels_per_node).

    #     Returns
    #     -------
    #     global_forecast : array, shape (T, num_nodes, C) or None
    #         Only on root; non-root ranks return None.
    #     """
    #     comm = self.comm
    #     rank = self.rank
    #     root = self.root

    #     T, d_local = local_forecast_flat.shape

    #     d_list  = self._d_list
    #     d_total = self._d_total

    #     assert d_local == d_list[rank], (
    #         f"Local forecast width {d_local} vs expected {d_list[rank]} on rank {rank}"
    #     )

    #     sendbuf = local_forecast_flat.ravel()
    #     mpi_dtype = MPI._typedict[sendbuf.dtype.char]

    #     if rank == root:
    #         recvcounts = [T * d for d in d_list]
    #         displs = np.zeros(len(d_list), dtype='i')
    #         displs[1:] = np.cumsum(recvcounts[:-1])
    #         recvbuf = np.empty(T * d_total, dtype=sendbuf.dtype)
    #     else:
    #         recvcounts = None
    #         displs = None
    #         recvbuf = None

    #     comm.Gatherv(
    #         [sendbuf, mpi_dtype],
    #         [recvbuf, recvcounts, displs, mpi_dtype],
    #         root=root,
    #     )

    #     if rank != root:
    #         return None

    #     # recvbuf is (T, d_total_flat)
    #     recvbuf = recvbuf.reshape(T, d_total)

    #     # Reconstruct (T, num_nodes, C) in node index order 0..num_nodes-1
    #     C = self.channels_per_node
    #     num_nodes = self.num_nodes
    #     global_forecast = np.empty((T, num_nodes, C), dtype=recvbuf.dtype)

    #     pos = 0
    #     for r, nodes_r in enumerate(self.node_partition):
    #         n_r = len(nodes_r)
    #         block = recvbuf[:, pos:pos + n_r * C]       # (T, n_r*C)
    #         block = block.reshape(T, n_r, C)            # (T, n_r, C)
    #         for j, node in enumerate(nodes_r):
    #             global_forecast[:, node, :] = block[:, j, :]
    #         pos += n_r * C

    #     return global_forecast

    def _gather_local_forecast(self, local_forecast_flat: np.ndarray):
        """
        Gather per-rank forecasts into a global tensor on root.

        Parameters
        ----------
        local_forecast_flat : array, shape (T, d_target_rank)
            Flattened over (target_nodes_rank, channels_per_node).

        Returns
        -------
        global_forecast : array, shape (T, num_nodes, C) or None
            Only on root; non-root ranks return None.
        """
        from mpi4py import MPI

        comm = self.comm
        rank = self.rank
        root = self.root

        T, d_local = local_forecast_flat.shape

        d_list  = self._d_list           # [d_target_r per rank]
        d_total = self._d_total          # sum(d_list)

        assert d_local == d_list[rank], (
            f"Local forecast width {d_local} vs expected {d_list[rank]} on rank {rank}"
        )

        # ---- key change: transpose before ravel so that features are contiguous ----
        sendbuf = np.ascontiguousarray(local_forecast_flat.T.ravel())  # shape (d_local * T,)
        mpi_dtype = MPI._typedict[sendbuf.dtype.char]

        if rank == root:
            recvcounts = [T * d for d in d_list]  # each rank sends T * d_r values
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

        # After Gatherv, recvbuf is (d_total * T,) with layout:
        #   [ rank0: (d0,T) as col-major chunk,
        #     rank1: (d1,T),
        #     ... ]
        #
        # So reshape to (d_total, T) then transpose back to (T, d_total)
        recvbuf = recvbuf.reshape(d_total, T).T   # (T, d_total)

        # Reconstruct (T, num_nodes, C) in node index order 0..num_nodes-1
        C = self.channels_per_node
        num_nodes = self.num_nodes
        global_forecast = np.empty((T, num_nodes, C), dtype=recvbuf.dtype)

        pos = 0
        for r, nodes_r in enumerate(self.node_partition):
            n_r = len(nodes_r)
            block = recvbuf[:, pos:pos + n_r * C]       # (T, n_r*C)
            block = block.reshape(T, n_r, C)            # (T, n_r, C)
            for j, node in enumerate(nodes_r):
                global_forecast[:, node, :] = block[:, j, :]
            pos += n_r * C

        return global_forecast


    # ----------------------------------------------------------------------
    # Training (input data is (T, num_nodes, C))
    # ----------------------------------------------------------------------
    def train_next_step_forecast(
        self,
        train_data: np.ndarray,
        discard_transient_length: int = 1000,
        beta: float = 1e-8,
        lts_trim_frac=None,
        lts_max_iter: int = 10,
        log_node_inputs: bool = False,
    ):
        """
        train_data : (T, num_nodes, channels_per_node)
        """
        n = self.n_steps_ahead
        C = self.channels_per_node

        # Extract our input / target nodes
        train_data_input_nodes  = train_data[:, self.input_nodes, :]   # (T, n_input_nodes,  C)
        train_data_target_nodes = train_data[:, self.target_nodes, :]  # (T, n_target_nodes, C)

        T_train = train_data_input_nodes.shape[0]
        assert T_train > discard_transient_length + n, \
            "Need T_train > discard_transient_length + n."

        # Flatten node+channel for RC core: (T, n_input_nodes*C)
        train_data_input_flat  = train_data_input_nodes.reshape(T_train, -1)
        train_data_target_flat = train_data_target_nodes.reshape(T_train, -1)

        # Open loop over local inputs
        self._run_open_loop(train_data_input_flat, log_node_inputs=log_node_inputs)

        features_for_fit = self.train_res_states[discard_transient_length:-n]
        if self.passthru:
            features_for_fit = np.hstack(
                (features_for_fit, train_data_input_flat[discard_transient_length:-n])
            )
        targets_for_fit = train_data_target_flat[discard_transient_length + n:]

        if self.passthru:
            # ------------------------------------------------------
            # Build passthru prior for multi-channel-per-node case
            # ------------------------------------------------------
            C = self.channels_per_node
            N_res = self.N

            target_nodes = self.target_nodes          # (num_target_nodes,)
            input_nodes  = self.input_nodes           # (num_input_nodes,)

            num_target_nodes = target_nodes.size
            num_input_nodes  = input_nodes.size

            d_target = num_target_nodes * C
            d_input  = num_input_nodes * C
            assert d_target == self.d_target, "Internal d_target mismatch"
            assert d_input  == self.d_input,  "Internal d_input mismatch"

            # Map node -> index in input_nodes
            input_node_index = {n: i for i, n in enumerate(input_nodes)}

            # Identity-like block on the input part: shape (d_target, d_input)
            passthru_block = np.zeros((d_target, d_input), dtype=float)

            # For each target node & channel, connect to the corresponding
            # input node & channel if that node is present in input_nodes.
            for t_pos, node in enumerate(target_nodes):
                assert node in input_node_index, (
                    f"Target node {node} is not in input_nodes; "
                    "this should not happen given the construction."
                )
                in_pos = input_node_index[node]
                for c in range(C):
                    row = t_pos * C + c         # which output channel
                    col = in_pos * C + c        # which input feature
                    passthru_block[row, col] = 1.0

            # Full prior = [zeros over reservoir state | passthru over inputs]
            prior = np.hstack(
                (np.zeros((d_target, N_res), dtype=float), passthru_block)
            )
        else:
            prior = np.zeros((self.d_target, self.N), dtype=float)

        if lts_trim_frac:
            self.W_out, trims = rc._fit_output_weights_lts(
                features_for_fit, targets_for_fit, beta=beta, prior=prior,
                trim_frac=lts_trim_frac, max_iter=lts_max_iter
            )
            self.trims = np.concatenate([
                np.zeros(discard_transient_length, dtype=bool),
                trims,
                np.zeros(n, dtype=bool),
            ])
        else:
            self.W_out = rc._fit_output_weights(
                features_for_fit, targets_for_fit, beta=beta, prior=prior
            )

        # Build local open-loop forecast over training segment
        features_all = self.train_res_states
        if self.passthru:
            features_all = np.hstack((features_all, train_data_input_flat))
        features_shifted = np.vstack(
            (np.full((n, features_all.shape[1]), np.nan), features_all[:-n])
        )
        self.local_open_loop_train_forecast = features_shifted @ self.W_out.T  # (T_train, d_target)

        global_forecast = self._gather_local_forecast(self.local_open_loop_train_forecast)

        if self.rank == self.root:
            self.open_loop_train_forecast = global_forecast  # (T_train, num_nodes, C)

    # ----------------------------------------------------------------------
    # Closed-loop forecast
    # ----------------------------------------------------------------------
    def make_closed_loop_forecast(self, forecast_steps: int):
        """
        Closed-loop prediction for the parallel network RC.

        Returns nothing, but on root sets:
          self.closed_loop_test_forecast : (forecast_steps, num_nodes, C)
        """
        comm = self.comm

        n = self.n_steps_ahead
        C = self.channels_per_node

        # Buffers over last n reservoir states and (optionally) last n inputs (flattened)
        res_state_buffer = self.train_res_states[-n:].copy()          # (n, N_res)
        data_buffer = self.train_data[-n:].copy() if self.passthru else None  # (n, d_input_flat) or None

        # Local closed-loop forecast for this rank's target channels (flattened)
        self.local_closed_loop_test_forecast = np.zeros(
            (forecast_steps, self.d_target),
            dtype=float
        )

        # Shorthand
        self_input_pos_nodes  = self.self_input_positions_nodes
        self_input_tgt_idx    = self.self_input_target_idx_nodes
        send_specs            = self.send_specs
        recv_specs            = self.recv_specs
        base_tag              = self._base_tag

        n_input_nodes  = self.num_input_nodes
        n_target_nodes = self.num_target_nodes

        for t in range(forecast_steps):

            # 1) Local prediction at this timestep
            if self.passthru:
                features = np.concatenate((res_state_buffer[0], data_buffer[0]))
            else:
                features = res_state_buffer[0]
            local_outputs_flat = self.W_out @ features  # (d_target = n_target_nodes*C,)
            self.local_closed_loop_test_forecast[t] = local_outputs_flat

            # reshape to node×channel for comm
            local_outputs_nodes = local_outputs_flat.reshape(n_target_nodes, C)  # (n_target_nodes, C)

            # 2) Build full input node×channel matrix for this rank
            u_nodes = np.empty((n_input_nodes, C), dtype=local_outputs_flat.dtype)

            # fill self-supplied nodes
            u_nodes[self_input_pos_nodes, :] = local_outputs_nodes[self_input_tgt_idx, :]

            # 3) Nonblocking communication for neighbor nodes
            recv_reqs = []
            recv_bufs = {}  # src -> (buffer, recv_idx_nodes)
            tag = base_tag + t

            # Post Irecv: for each src, expect (#common_nodes * C) values
            for (src, recv_idx_nodes, common_nodes) in recv_specs:
                buf = np.empty((common_nodes.size, C), dtype=local_outputs_flat.dtype)
                req = comm.Irecv(buf, source=src, tag=tag)
                recv_reqs.append(req)
                recv_bufs[src] = (buf, recv_idx_nodes)

            # Post Isend
            send_reqs = []
            for (dest, send_idx_nodes, common_nodes) in send_specs:
                # Extract rows for these nodes, shape (common_nodes.size, C)
                buf = local_outputs_nodes[send_idx_nodes, :].copy()
                req = comm.Isend(buf, dest=dest, tag=tag)
                send_reqs.append(req)

            if recv_reqs or send_reqs:
                MPI.Request.Waitall(recv_reqs + send_reqs)

            # 4) Fill in remote inputs
            for src, (buf, recv_idx_nodes) in recv_bufs.items():
                u_nodes[recv_idx_nodes, :] = buf  # buf shape (n_common, C)

            # 5) Update reservoir state using flattened inputs
            u_flat = u_nodes.reshape(-1)  # (n_input_nodes*C,)
            prev_res_state = res_state_buffer[-1]
            res_state = (
                (1.0 - self.leakage) * prev_res_state
                + self.leakage * self.activation_func(
                    self.A @ prev_res_state
                    + self.W_in @ u_flat
                    + self.bias
                )
            )

            # 6) Roll buffers forward
            res_state_buffer = np.vstack([res_state_buffer[1:], res_state])
            if self.passthru:
                data_buffer = np.vstack([data_buffer[1:], u_flat])

        # Gather global closed-loop forecast on root, as (T, num_nodes, C)
        global_forecast = self._gather_local_forecast(self.local_closed_loop_test_forecast)
        if self.rank == self.root:
            self.closed_loop_test_forecast = global_forecast

    # ----------------------------------------------------------------------
    # Consistency checks (node-level)
    # ----------------------------------------------------------------------
    def check_consistency(self):
        """
        Node-level consistency checks:

        - node_partition is a disjoint partition of {0..num_nodes-1}.
        - For every send (src,dest, nodes) there is a matching recv with same nodes.
        """
        comm = self.comm
        rank = self.rank

        local_targets_nodes = self.target_nodes
        local_inputs_nodes  = self.input_nodes

        all_targets = comm.gather(local_targets_nodes, root=0)
        all_inputs  = comm.gather(local_inputs_nodes,  root=0)

        if rank == 0:
            flat_targets = np.concatenate(all_targets)
            flat_inputs  = np.concatenate(all_inputs)

            # targets disjoint & cover 0..num_nodes-1
            assert flat_targets.size == np.unique(flat_targets).size, \
                "node_partition contains duplicate nodes across ranks"
            assert np.array_equal(np.sort(flat_targets), np.arange(self.num_nodes)), \
                "node_partition must cover all nodes exactly once"

            # Every input node should be present as some target
            uniq_targets = np.unique(flat_targets)
            uniq_inputs  = np.unique(flat_inputs)
            assert np.all(np.isin(uniq_inputs, uniq_targets)), \
                "Some input nodes are not present in any target_nodes"

        # Check send/recv symmetry
        send_map = {}
        for (dest, send_idx_nodes, common) in self.send_specs:
            send_map[(rank, dest)] = np.sort(common)

        recv_map = {}
        for (src, recv_idx_nodes, common) in self.recv_specs:
            recv_map[(src, rank)] = np.sort(common)

        all_send = comm.gather(send_map, root=0)
        all_recv = comm.gather(recv_map, root=0)

        if rank == 0:
            merged_send = {}
            merged_recv = {}
            for m in all_send:
                merged_send.update(m)
            for m in all_recv:
                merged_recv.update(m)

            assert set(merged_send.keys()) == set(merged_recv.keys()), \
                "Mismatch between send and recv communication pairs"

            for key in merged_send.keys():
                s = merged_send[key]
                r = merged_recv[key]
                assert np.array_equal(s, r), (
                    f"Node mismatch between send and recv for pair {key}: "
                    f"send {s}, recv {r}"
                )

        comm.Barrier()


if __name__ == "__main__":
    from mpi4py import MPI
    import numpy as np
    import networkx as nx
    import sys
    import matplotlib.pyplot as plt
    from scipy.special import expit as sigmoid

    # ---------------- Interaction network over nodes ----------------
    G = nx.DiGraph()
    G.add_nodes_from([0, 1])   # nodes 0,1
    G.add_edge(0, 1)           # 0 → 1

    # Node-level partition: one node per reservoir
    node_partition = [
        np.array([0]),  # rank 0 predicts node 0
        np.array([1]),  # rank 1 predicts node 1
    ]
    num_reservoirs = len(node_partition)
    channels_per_node = 2

    # ---------------- MPI split ----------------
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

    # ---------------- Define reservoir matrices ----------------
    rng = np.random.default_rng(123)

    def random_reservoir_matrix(N, radius=0.9):
        A = rng.uniform(-1, 1, size=(N, N))
        vals = np.linalg.eigvals(A)
        A /= np.max(np.abs(vals))
        return radius * A

    N_res = 30
    As = [random_reservoir_matrix(N_res) for _ in range(num_reservoirs)]

    # We need to know, for sizing W_in, how many *input nodes* each rank gets:
    def compute_input_nodes(G: nx.DiGraph, node_partition):
        out = []
        for nodes in node_partition:
            neigh = set(int(n) for n in nodes)
            for n in nodes:
                for u in G.predecessors(int(n)):
                    neigh.add(int(u))
            out.append(np.array(sorted(neigh), dtype=int))
        return out

    node_part_and_nei = compute_input_nodes(G, node_partition)

    # For each rank r, input_nodes = node_part_and_nei[r]
    # so d_input_flat = len(input_nodes) * channels_per_node
    W_ins = []
    for inp_nodes in node_part_and_nei:
        d_input_flat = inp_nodes.size * channels_per_node
        W_ins.append(rng.uniform(-0.5, 0.5, size=(N_res, d_input_flat)))

    bias = 0.0

    # ---------------- Build parallel model ----------------
    model = ParallelNetworkRC(
        interaction_network=G,
        As=As,
        W_ins=W_ins,
        bias=bias,
        comm=comm,
        partition=node_partition,
        channels_per_node=channels_per_node,
        leakage=0.4,
        activation_func=np.tanh,
        n_steps_ahead=1,
        passthru=False,
        root=root,
    )

    # ---------------- Ground truth dynamics ----------------
    # x(t) ∈ R^{2×2}: [node, channel]
    # x[0,:] = node0 (2-dim), x[1,:] = node1 (2-dim).
    #
    # node0(t+1) = A0 @ node0(t)
    # node1(t+1) = Bself @ node1(t) + Bdrive @ node0(t)

    T_total = 1500
    T_train = 1000
    T_pred  = 400

    x = np.zeros((T_total, 2, 2), dtype=float)
    x[0, 0, :] = np.array([1.0, -0.5])  # node0 initial
    x[0, 1, :] = np.array([0.3, 0.8])   # node1 initial

    A0 = np.array([[0.99, 0.01],
                   [-0.02, 0.97]])
    Bself = 0.92 * np.eye(2)
    Bdrive = 0.08 * np.eye(2)

    for t in range(T_total - 1):
        node0 = x[t, 0, :]  # (2,)
        node1 = x[t, 1, :]  # (2,)

        node0_next = A0 @ node0
        node1_next = Bself @ node1 + Bdrive @ node0

        x[t+1, 0, :] = node0_next
        x[t+1, 1, :] = node1_next

    global_train = x[:T_train]                 # (T_train, 2, 2)
    true_future  = x[T_train:T_train + T_pred] # (T_pred, 2, 2)

    # ---------------- Train ----------------
    model.train_next_step_forecast(
        train_data=global_train,
        discard_transient_length=200,
        beta=1e-6,
    )

    # ---------------- Closed-loop forecast ----------------
    model.make_closed_loop_forecast(forecast_steps=T_pred)

    if rank == root:
        forecast = model.closed_loop_test_forecast  # (T_pred, 2, 2)
        print("Closed-loop forecast shape:", forecast.shape)

        # RMSE per node-channel
        mse = np.mean((forecast - true_future) ** 2, axis=0)  # (2,2)
        rmse = np.sqrt(mse)
        print("RMSE per [node, channel]:")
        print(rmse)

        # ------------- Plot train vs true vs forecast -------------
        import matplotlib.pyplot as plt

        t_train = np.arange(T_train)
        t_future = np.arange(T_train, T_train + T_pred)

        plt.figure(figsize=(10, 6))

        labels = []
        for node in range(2):
            for ch in range(2):
                color = f"C{(node*2 + ch) % 10}"
                label_base = f"node{node}_ch{ch}"

                # Flatten for plotting
                train_series = global_train[:, node, ch]
                true_series  = true_future[:, node, ch]
                pred_series  = forecast[:, node, ch]

                plt.plot(
                    t_train, train_series,
                    color=color, alpha=0.7,
                    label=label_base + " (train)" if not labels else None
                )
                plt.plot(
                    t_future, true_series,
                    color=color, linestyle="-", linewidth=1.5,
                    label=label_base + " (true)" if not labels else None
                )
                plt.plot(
                    t_future, pred_series,
                    color=color, linestyle="--", linewidth=2,
                    label=label_base + " (RC)" if not labels else None
                )
                labels.append(True)

        plt.axvline(x=T_train, color="k", linestyle="--", linewidth=2)
        ymin, ymax = plt.ylim()
        plt.text(
            T_train + 5, ymax - 0.05 * (ymax - ymin),
            "Forecast region",
            fontsize=9,
            verticalalignment="top"
        )

        plt.title("2 nodes × 2 channels per node: train / true future / RC forecast")
        plt.xlabel("time step")
        plt.ylabel("value")
        plt.tight_layout()
        plt.savefig("two_nodes_two_channels_parallel_rc.png")
        print("Saved two_nodes_two_channels_parallel_rc.png")

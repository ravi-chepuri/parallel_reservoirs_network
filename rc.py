import numpy as np
from numpy.random import default_rng
from scipy import sparse
from scipy.sparse import linalg
from scipy.special import expit as sigmoid
from sklearn.linear_model import Ridge
from dataclasses import dataclass


# @dataclass
# class Hyperparameters:
#     # RC
#     num_inputs : int = 3
#     N : int = 50
#     degree : float = 10.
#     radius : float = 0.9
#     leakage : float = 1.0
#     bias : float = 0.5
#     sigma : float = 1.
#     discard_transient_length : int = 1000
#     beta : float = 1e-8
#     activation_func : '...' = np.tanh
#     # data
#     dt : float = 0.06
#     int_dt : float = 0.001  # integration time step
#     train_length : int = 10000
#     prediction_steps : int = 10000


## DEFINING MATRICES ##

def _rescale_matrix(A, spectral_radius):
    if not isinstance(A, sparse.csr.csr_matrix):
        A = sparse.csr_matrix(A)
    eigenvalues, _ = linalg.eigs(A)
    max_eigenvalue = max(abs(eigenvalues))
    A_scaled = A / max_eigenvalue * spectral_radius
    return(A_scaled)


def generate_W_in(num_inputs, res_size, sigma):
    """TODO"""
    rng = default_rng()
    W_in = sigma * (-1 + 2 * rng.random((res_size, num_inputs)))
    return W_in

def generate_W_in_sparse(num_inputs, res_size, sigma, p):
    """TODO"""
    rng = default_rng()
    W_in = sigma * (-1 + 2 * rng.random((res_size, num_inputs)))
    mask = rng.binomial(1, p, size=(res_size, num_inputs))
    return W_in * mask


def erdos_renyi_reservoir(size, degree, radius):
    """TODO"""
    rng = default_rng()
    nonzero_mat = rng.random((size, size)) < degree / size # matrix of 1s
    random_weights_mat = -1 + 2 * rng.random((size, size)) # uniform distribution on [-1, 1] at each matrix element
    A = nonzero_mat * random_weights_mat
    A[A == -0.0] = 0.0
    sA = sparse.csr_matrix(A)

    # return rescale(sA, radius)

    try:
        sA_rescaled = _rescale_matrix(sA, radius)
        return sA_rescaled
    except linalg.ArpackNoConvergence:
        return erdos_renyi_reservoir(size, degree, radius)
    

def heterogenize_incoming_weights(matrix, factors):
    assert factors.size == matrix.shape[0]
    return matrix * factors[:, np.newaxis]


## CORE RC MECHANICS

# def _fit_output_weights(features, targets, beta, prior=None):
#     clf = Ridge(alpha=beta, fit_intercept=False, solver='cholesky')
#     if prior is None:
#         clf.fit(features, targets)
#         return clf.coef_
#     else:  # set V = W - prior, do ridge regression on V, then add prior back at the end
#         adjusted_targets = targets - features @ prior.T
#         clf.fit(features, adjusted_targets)
#         return clf.coef_ + prior
    
def _fit_output_weights(features, targets, beta, prior=None):
    """
    features : (T, D)
    targets  : (T, M) or (T,)  → will reshape to (T, 1)
    beta     : scalar or (D,)
    prior    : (M, D) or None  # same orientation as sklearn.coef_
    
    Returns
    -------
    weights : (M, D)  # same convention as sklearn Ridge (coef_)
    """
    # Convert inputs
    X = np.asarray(features)  # (T, D)
    Y = np.asarray(targets)

    # Ensure targets are 2D: (T, M)
    if Y.ndim == 1:
        Y = Y[:, None]

    T, D = X.shape
    T2, M = Y.shape
    assert T == T2, "Mismatch in number of time steps between features and targets."

    # Handle scalar vs vector beta
    if np.isscalar(beta):
        beta_vec = np.full(D, float(beta))
    else:
        beta_vec = np.asarray(beta, float)
        assert beta_vec.shape == (D,), "`beta` must be scalar or shape (D,)"

    # Regularizer matrix
    R = np.diag(beta_vec)

    # Common components of normal equation
    A = X.T @ X + R      # (D, D)

    if prior is None:
        B = X.T @ Y        # (D, M)
        W = np.linalg.solve(A, B).T    # → (M, D)
        return W

    else:
        prior = np.asarray(prior)
        assert prior.shape == (M, D), "`prior` must be shape (M, D)"

        # residual target considering prior
        Y_adj = Y - X @ prior.T        # (T, M)
        B = X.T @ Y_adj                # (D, M)
        V = np.linalg.solve(A, B).T    # (M, D)
        return prior + V               # add prior back

    

def _fit_output_weights_lts(features, targets, beta, prior=None, trim_frac=0.2, max_iter=10):
    """
    Fit RC readout weights using ridge + least trimmed squares.
    Returns
    -------
    coef_ : ndarray
        Output weights
    mask : ndarray of shape (T,)
        Boolean mask of inliers kept in the final fit.
    """

    timesteps = features.shape[0]
    h = int(np.ceil((1 - trim_frac) * timesteps))
    if h <= 0:
        raise ValueError("trim_frac too large; no timesteps left.")

    # start with all samples as inliers
    mask = np.ones(timesteps, dtype=bool)

    for iter in range(max_iter):
        # fit ridge on current inliers
        coef = _fit_output_weights(features[mask], targets[mask], beta, prior=prior)

        # compute residual norms on all samples
        preds = features @ coef.T  # (T, d)
        resid = np.linalg.norm(preds - targets, axis=1)

        # select h smallest residuals
        new_mask = np.zeros_like(mask)
        keep_idx = np.argpartition(resid, h-1)[:h]
        new_mask[keep_idx] = True

        # stop if mask stabilizes
        if np.array_equal(new_mask, mask):
            print(f'LTS iterations: {iter}')
            return coef, mask
        mask = new_mask

    raise Exception('LTS maximum iterations exceeded')


class RC:

    def __init__(self, A, W_in, bias, leakage=1., activation_func=sigmoid, n_steps_ahead=1, passthru=False):

        self.N = A.shape[0]
        assert W_in.shape[0] == self.N, 'Adjacency matrix and input matrix shapes don\'t match'
        self.d = W_in.shape[1]
        
        self.A = A
        self.W_in = W_in
        
        self.leakage = leakage
        self.activation_func = activation_func

        self.n_steps_ahead = n_steps_ahead
        self.passthru = passthru

        if np.isscalar(bias):
            self.bias = np.full((self.N), bias)
        else:
            assert bias.shape == (self.N,), 'Bias vector doesn\'t match adjacency matrix shape'
            self.bias = bias


    def _run_open_loop(self, train_data, init_res_state=None, log_node_inputs=False):
        train_steps = train_data.shape[0]
        self.train_data = train_data
        self.train_res_states = np.zeros((train_steps, self.N))
        if init_res_state is None:
            init_res_state = np.zeros(self.N)
        if log_node_inputs:
            self.train_node_inputs = np.zeros((train_steps, self.N))

        prev_res_state = init_res_state
        for t in range(train_steps):
            node_inputs = self.A @ prev_res_state \
                        + self.W_in @ train_data[t] \
                        + self.bias
            self.train_res_states[t] = (1 - self.leakage) * prev_res_state \
                                         + self.leakage * self.activation_func(node_inputs)
            prev_res_state = self.train_res_states[t]

            if log_node_inputs:
                self.train_node_inputs[t] = node_inputs
    

    def train_next_step_forecast(self, input_data, discard_transient_length=1000, beta=1e-8,
                                 lts_trim_frac=None, lts_max_iter=10,
                                 log_node_inputs=False):
        n = self.n_steps_ahead

        self._run_open_loop(input_data, log_node_inputs=log_node_inputs)
        features_for_fit = self.train_res_states[discard_transient_length:-n]
        if self.passthru:
            features_for_fit = np.hstack((features_for_fit, self.train_data[discard_transient_length:-n]))
        targets_for_fit = self.train_data[discard_transient_length+n:]

        if self.passthru:
            prior = np.hstack((np.zeros((self.d, self.N)), np.eye(self.d)))  # identity prior for passthru
        else:
            prior = np.zeros((self.d, self.N))

        if lts_trim_frac:
            self.W_out, trims = _fit_output_weights_lts(features_for_fit, targets_for_fit, beta=beta, prior=prior,
                                                    trim_frac=lts_trim_frac, max_iter=lts_max_iter)
            self.trims = np.concatenate([np.zeros(discard_transient_length, dtype=bool), 
                                         trims, 
                                         np.zeros(n, dtype=bool)])
        else:
            self.W_out = _fit_output_weights(features_for_fit, targets_for_fit, beta=beta, prior=prior)

        features = np.hstack((self.train_res_states, input_data)) if self.passthru else self.train_res_states
        features = np.vstack((np.full((n, features.shape[1]), np.nan), features[:-n]))
        self.open_loop_train_forecast = features @ self.W_out.T


    # def make_closed_loop_forecast(self, forecast_steps):
    #     """Closed loop prediction"""

    #     prev_res_state = self.train_res_states[-1]
    #     prev_data = self.train_data[-1] if self.passthru else None  # don't need if not using passthru

    #     self.closed_loop_test_forecast = np.zeros((forecast_steps, self.d))
    #     for t in range(forecast_steps):
    #         features = np.concatenate((prev_res_state, prev_data)) if self.passthru else prev_res_state
    #         self.closed_loop_test_forecast[t] = self.W_out @ features
    #         res_state = (1 - self.leakage) * prev_res_state \
    #                     + self.leakage * self.activation_func(self.A @ prev_res_state \
    #                                                         + self.W_in @ self.closed_loop_test_forecast[t] \
    #                                                         + self.bias)
    #         prev_res_state = res_state
    #         if self.passthru: 
    #             prev_data = self.closed_loop_test_forecast[t]


    def make_closed_loop_forecast(self, forecast_steps):
        """Closed loop prediction"""

        n = self.n_steps_ahead

        # buffers of previous reservoir states and datas. If using n_steps_ahead=1 (typical case), contains only 1 timestep
        res_state_buffer = self.train_res_states[-n:]
        data_buffer = self.train_data[-n:] if self.passthru else None  # don't need if not using passthru

        self.closed_loop_test_forecast = np.zeros((forecast_steps, self.d))
        for t in range(forecast_steps):
            features = np.concatenate((res_state_buffer[0], data_buffer[0])) if self.passthru else res_state_buffer[0]
            self.closed_loop_test_forecast[t] = self.W_out @ features
            res_state = (1 - self.leakage) * res_state_buffer[-1] \
                        + self.leakage * self.activation_func(self.A @ res_state_buffer[-1] \
                                                            + self.W_in @ self.closed_loop_test_forecast[t] \
                                                            + self.bias)
            
            res_state_buffer = np.vstack([res_state_buffer[1:], res_state])
            if self.passthru: 
                data_buffer = np.vstack([data_buffer[1:], self.closed_loop_test_forecast[t]])
            

    def _run_open_loop_test(self, test_data, init_res_state=None):
        """Open loop on the test data. if the test data immediately follows the train data, use
        init_res_state=self.train_res_states[-1]
        Only run after training"""
        test_steps = test_data.shape[0]
        self.test_data = test_data
        self.test_res_states = np.zeros((test_steps, self.N))
        if init_res_state is None:
            init_res_state = np.zeros(self.N)
        prev_res_state = init_res_state

        for t in range(test_steps):
            self.test_res_states[t] = (1 - self.leakage) * prev_res_state \
                                         + self.leakage * self.activation_func(self.A @ prev_res_state \
                                                                               + self.W_in @ test_data[t] \
                                                                               + self.bias)
            prev_res_state = self.test_res_states[t]
            
    
    # def make_open_loop_forecast(self, test_data):
    #     self._run_open_loop_test(test_data, init_res_state=self.train_res_states[-1])
    #     features = np.hstack((self.test_res_states, test_data)) if self.passthru else self.test_res_states
    #     last_training = np.concatenate((self.train_res_states[-1], self.train_data[-1])) if self.passthru else self.train_res_states[-1]
    #     features = np.vstack((last_training, features[:-1]))

    #     self.open_loop_test_forecast = features @ self.W_out.T


    def make_open_loop_forecast(self, test_data):
        n = self.n_steps_ahead
        self._run_open_loop_test(test_data, init_res_state=self.train_res_states[-1])
        features = np.hstack((self.test_res_states, test_data)) if self.passthru else self.test_res_states
        last_training = np.hstack((self.train_res_states[-n:], self.train_data[-n:])) if self.passthru else self.train_res_states[-n:]
        features = np.vstack((last_training, features[:-n]))

        self.open_loop_test_forecast = features @ self.W_out.T


    def make_open_loop_forecast_resync(self, test_data, resync_steps=100, init_res_state=None):
        n = self.n_steps_ahead
        assert n <= resync_steps, 'n_steps_ahead is longer than resync length'
        self._run_open_loop_test(test_data, init_res_state=init_res_state)
        features = np.hstack((self.test_res_states, test_data)) if self.passthru else self.test_res_states
        features = features[resync_steps-n:-n]  # only forecast after resync signal
        self.open_loop_test_forecast = features @ self.W_out.T



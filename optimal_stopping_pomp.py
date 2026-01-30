"""
Optimal Stopping of Partially Observable Markov Processes:
A Filtering-Based Duality Approach

Implementation of Ye & Zhou (2012)

This code implements:
- Hidden Markov Model for American option pricing under stochastic volatility (Section V)
- Algorithm 2: Particle Filtering (Section III-A)
- LSMC Method: Least-Squares Monte Carlo for suboptimal stopping policies
- Algorithm 3: Nested Simulation for martingale difference estimation (Section III-B)
- Algorithm 1: Filtering-Based Martingale Duality Approach (Section III)
"""

import numpy as np
from numpy.random import default_rng
from typing import Tuple, Callable, List


# =============================================================================
# MODEL SETUP (Section V, Equations 19-20)
# =============================================================================

class StochasticVolatilityModel:
    """
    Hidden Markov Model for American option pricing under stochastic volatility.

    State equation (hidden, eq. 20):
        X_{t+1} = X_t * exp(-λδ) + θ(1 - exp(-λδ)) + γ * sqrt((1-exp(-2λδ))/(2λ)) * Z^2_{t+1}
        where Z^2_t ~ N(0, μ²)

    Observation equation (eq. 19 with Remark 1 interpretation):
        S_{t+1} = S_t * exp((r - σ²_{t+1}/2)δ + σ_{t+1} * μ * sqrt(δ) * Z^1_{t+1})
        where σ_t = exp(X_t) is the volatility, Z^1_t ~ N(0,1)

    The parameter μ controls observation noise - it scales both:
    - The hidden state noise variance (Z^2 ~ N(0, μ²))
    - The observation diffusion coefficient (σ * μ * sqrt(δ))

    The asset price S_t is observed; the log-volatility X_t is hidden.
    """

    def __init__(self, r: float, K: float, delta: float, T: int,
                 theta: float, lam: float, gamma: float, mu: float,
                 S0: float, X0: float = None, seed: int = None):
        """
        Parameters (from Section V):
            r: constant interest rate
            K: strike price
            delta: time period between equally-spaced time points
            T: number of exercise opportunities (t = 1, ..., T)
            theta: mean reversion value for log-volatility
            lam: mean reversion rate (λ)
            gamma: volatility of the log-volatility process (γ)
            mu: controls observation noise (μ)
            S0: initial asset price
            X0: initial log-volatility (defaults to theta if None)
        """
        self.r = r
        self.K = K
        self.delta = delta
        self.T = T
        self.theta = theta
        self.lam = lam
        self.gamma = gamma
        self.mu = mu
        self.S0 = S0
        self.X0 = X0 if X0 is not None else theta

        # Precompute constants for efficiency
        self.exp_neg_lam_delta = np.exp(-lam * delta)
        self.one_minus_exp = 1 - self.exp_neg_lam_delta
        self.vol_coeff = gamma * np.sqrt((1 - np.exp(-2 * lam * delta)) / (2 * lam))

        self.rng = default_rng(seed)

    def simulate_hidden_state(self, X_prev: np.ndarray, rng=None) -> np.ndarray:
        """
        Simulate X_{t+1} given X_t using the Ornstein-Uhlenbeck dynamics (eq. 20).

        X_{t+1} = X_t * exp(-λδ) + θ(1 - exp(-λδ)) + γ * sqrt(...) * Z^2_{t+1}
        where Z^2_{t+1} ~ N(0, μ²)

        Args:
            X_prev: Current hidden state
            rng: Optional random generator (uses self.rng if None)
        """
        if rng is None:
            rng = self.rng
        n = X_prev.shape[0] if isinstance(X_prev, np.ndarray) else 1
        Z2 = rng.normal(0, self.mu, size=n)
        X_next = (X_prev * self.exp_neg_lam_delta +
                  self.theta * self.one_minus_exp +
                  self.vol_coeff * Z2)
        return X_next

    def simulate_observation(self, X_next: np.ndarray, S_prev: np.ndarray, rng=None) -> np.ndarray:
        """
        Simulate S_{t+1} given X_{t+1} and S_t using asset price dynamics (eq. 19).

        Based on Remark 1 in the paper, the observation variance includes μ²:
        S_{t+1} = S_t * exp((r - σ²/2)δ + σ * μ * sqrt(δ) * Z^1_{t+1})
        where σ = exp(X_{t+1}), Z^1_{t+1} ~ N(0,1)

        The μ parameter controls the observation noise level (how much the asset
        price fluctuates relative to the volatility signal).

        Args:
            X_next: Hidden state at next time
            S_prev: Current observed price
            rng: Optional random generator (uses self.rng if None)
        """
        if rng is None:
            rng = self.rng
        n = X_next.shape[0] if isinstance(X_next, np.ndarray) else 1
        sigma = np.exp(X_next)  # volatility σ_t = exp(X_t)
        Z1 = rng.normal(0, 1, size=n)

        drift = (self.r - 0.5 * sigma**2) * self.delta
        # μ scales the diffusion coefficient as per Remark 1
        diffusion = sigma * self.mu * np.sqrt(self.delta) * Z1
        S_next = S_prev * np.exp(drift + diffusion)
        return S_next

    def observation_likelihood(self, S_next: np.ndarray, X_next: np.ndarray,
                               S_prev: np.ndarray) -> np.ndarray:
        """
        Compute p(S_t | X_t, S_{t-1}) for particle filtering (Remark 1).

        From Remark 1:
        p(S_t|X_t, S_{t-1}) = (1 / (S_t * sqrt(2π * σ² * δ * μ²))) *
                              exp(-(log(S_t/S_{t-1}) - (r - σ²/2)δ)² / (2 * σ² * δ * μ²))

        The variance is σ²δμ² because μ scales the observation noise.
        """
        sigma = np.exp(X_next)
        variance = sigma**2 * self.delta * self.mu**2  # variance includes μ² per Remark 1

        log_ratio = np.log(S_next / S_prev)
        mean = (self.r - 0.5 * sigma**2) * self.delta

        # Gaussian likelihood with μ² in variance
        likelihood = (1.0 / (S_next * np.sqrt(2 * np.pi * variance))) * \
                     np.exp(-0.5 * (log_ratio - mean)**2 / variance)
        return likelihood

    def payoff(self, t: int, S: np.ndarray) -> np.ndarray:
        """
        Put option payoff (discounted), from Section V:
        g(t, S_t) = max{exp(-rδt) * (K - S_t), 0}
        """
        discount = np.exp(-self.r * self.delta * t)
        return np.maximum(discount * (self.K - S), 0)

    def generate_path(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a single path of (X_0:T, S_0:T) for the hidden Markov model.
        Returns hidden states X and observed prices S.
        """
        X = np.zeros(self.T + 1)
        S = np.zeros(self.T + 1)
        X[0] = self.X0
        S[0] = self.S0

        for t in range(self.T):
            X[t+1] = self.simulate_hidden_state(np.array([X[t]]))[0]
            S[t+1] = self.simulate_observation(np.array([X[t+1]]), np.array([S[t]]))[0]

        return X, S

    def generate_paths(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate N paths of (X_0:T, S_0:T).
        Returns arrays of shape (N, T+1).
        """
        X = np.zeros((N, self.T + 1))
        S = np.zeros((N, self.T + 1))
        X[:, 0] = self.X0
        S[:, 0] = self.S0

        for t in range(self.T):
            X[:, t+1] = self.simulate_hidden_state(X[:, t])
            S[:, t+1] = self.simulate_observation(X[:, t+1], S[:, t])

        return X, S


# =============================================================================
# ALGORITHM 2: PARTICLE FILTERING (Section III-A, page 3)
# =============================================================================

class ParticleFilter:
    """
    Particle filtering to approximate the filtering distribution Π_t.

    From Section III-A:
    The particle filtering method approximates π_t by m particles {x^(1)_t, ..., x^(m)_t},
    i.e., a discrete distribution: π^m_t = (1/m) * Σ δ_{x^(i)_t}
    """

    def __init__(self, model: StochasticVolatilityModel, m: int, seed: int = None):
        """
        Parameters:
            model: the stochastic volatility model
            m: number of particles
        """
        self.model = model
        self.m = m
        self.rng = default_rng(seed)

    def initialize(self) -> np.ndarray:
        """
        Step 1 of Algorithm 2: Initialize particles.
        Draw m i.i.d. samples from the prior distribution π_0.

        We assume X_0 is known (= θ), so all particles start at X_0.
        In practice, could use a distribution around X_0.
        """
        # All particles initialized at X_0 (as per Section V: X_0 = θ)
        particles = np.full(self.m, self.model.X0)
        return particles

    def update(self, particles_prev: np.ndarray, S_prev: float, S_curr: float) -> np.ndarray:
        """
        Step 2 of Algorithm 2: Update particles given new observation.

        - Prediction: Draw x̄^(i)_t from P(X_t | X_{t-1} = x^(i)_{t-1})
        - Bayes' Updating: Compute weights w^(i)_t = p(S_t | x̄^(i)_t, S_{t-1}) / Σ p(...)
        - Resampling: Draw new particles from the weighted distribution
        """
        # Prediction step: propagate particles through state dynamics
        particles_pred = self.model.simulate_hidden_state(particles_prev)

        # Bayes' updating: compute importance weights
        likelihoods = self.model.observation_likelihood(
            S_curr * np.ones(self.m), particles_pred, S_prev * np.ones(self.m)
        )

        # Normalize weights
        weights = likelihoods / (np.sum(likelihoods) + 1e-300)  # avoid division by zero

        # Resampling: draw particles according to weights
        indices = self.rng.choice(self.m, size=self.m, replace=True, p=weights)
        particles_new = particles_pred[indices]

        return particles_new

    def filter_path(self, S_path: np.ndarray) -> List[np.ndarray]:
        """
        Run particle filtering on an entire observation path S_0:T.

        Returns list of particle arrays [π^m_0, π^m_1, ..., π^m_T].
        Each π^m_t is an array of m particles approximating the filtering distribution.
        """
        particles_history = []

        # Initialize
        particles = self.initialize()
        particles_history.append(particles.copy())

        # Filter through time
        for t in range(1, len(S_path)):
            particles = self.update(particles, S_path[t-1], S_path[t])
            particles_history.append(particles.copy())

        return particles_history


# =============================================================================
# LSMC METHOD: Least-Squares Monte Carlo (Reference [7] in paper)
# =============================================================================

class LSMC:
    """
    Least-Squares Monte Carlo method for computing suboptimal stopping policies.

    This provides the lower bound (LB) and the suboptimal stopping time τ
    needed for Algorithm 1.

    From Section V: The basis functions used are
    H1 = {L0(S), L0²(S), L1(S), L1²(S), L0(S)L1(S), 1}
    where L0(x) = x, L1(x) = max{K - x, 0}
    """

    def __init__(self, model: StochasticVolatilityModel, seed: int = None):
        self.model = model
        self.rng = default_rng(seed)

    def basis_functions(self, S: np.ndarray) -> np.ndarray:
        """
        Compute basis functions H1 from Section V:
        H1 = {L0(S), L0²(S), L1(S), L1²(S), L0(S)L1(S), 1}
        where L0(x) = x, L1(x) = max{K - x, 0}

        Note: These basis functions only depend on asset price S (not volatility),
        so the resulting policy is F^Y_t-adapted (observable filtration).
        """
        L0 = S
        L1 = np.maximum(self.model.K - S, 0)

        # Stack basis functions: [L0, L0², L1, L1², L0*L1, 1]
        basis = np.column_stack([
            L0,
            L0**2,
            L1,
            L1**2,
            L0 * L1,
            np.ones_like(S)
        ])
        return basis

    def fit(self, N_paths: int = 50000) -> Tuple[np.ndarray, float]:
        """
        Fit LSMC to get continuation value approximations C̃_t(X_t, Y_t).

        Returns:
            coefficients: array of shape (T, n_basis) with regression coefficients
            lower_bound: estimated option price (lower bound)
        """
        # Generate training paths (both hidden and observed)
        X_paths, S_paths = self.model.generate_paths(N_paths)

        T = self.model.T
        n_basis = 6  # number of basis functions

        # Store regression coefficients for each time step
        # These define C̃_t in equation (16)
        coefficients = np.zeros((T + 1, n_basis))

        # Cash flows at each path (working backwards)
        # Initialize with terminal payoff
        cash_flows = self.model.payoff(T, S_paths[:, T])
        stopping_times = np.full(N_paths, T)

        # Backward induction (Longstaff-Schwartz algorithm)
        for t in range(T - 1, 0, -1):
            # Current payoff if we stop now
            exercise_value = self.model.payoff(t, S_paths[:, t])

            # Only consider in-the-money paths for regression
            itm = exercise_value > 0

            if np.sum(itm) > n_basis:  # need enough points for regression
                # Discounted future cash flows
                discount = np.exp(-self.model.r * self.model.delta)
                continuation_value = discount * cash_flows[itm]

                # Regression to estimate continuation value
                basis = self.basis_functions(S_paths[itm, t])

                # Solve least squares: C̃_t = basis @ coefficients
                coeffs, _, _, _ = np.linalg.lstsq(basis, continuation_value, rcond=None)
                coefficients[t] = coeffs

                # Predicted continuation value for ITM paths
                predicted_continuation = basis @ coeffs

                # Exercise if immediate payoff exceeds continuation
                exercise = exercise_value[itm] >= predicted_continuation

                # Update cash flows and stopping times
                cash_flows[itm] = np.where(exercise, exercise_value[itm],
                                           discount * cash_flows[itm])
                stopping_times[itm] = np.where(exercise, t, stopping_times[itm])

            # For OTM paths, just discount the cash flow
            otm = ~itm
            cash_flows[otm] = np.exp(-self.model.r * self.model.delta) * cash_flows[otm]

        # Lower bound: average discounted payoff at stopping times
        # Need to re-evaluate on fresh paths for unbiased estimate
        lower_bound = self._evaluate_policy(coefficients, N_paths)

        return coefficients, lower_bound

    def _evaluate_policy(self, coefficients: np.ndarray, N_paths: int) -> float:
        """
        Evaluate the stopping policy on fresh paths to get unbiased lower bound.
        """
        _, S_paths = self.model.generate_paths(N_paths)
        T = self.model.T

        # Track if each path has stopped
        stopped = np.zeros(N_paths, dtype=bool)
        payoffs = np.zeros(N_paths)

        for t in range(1, T + 1):
            exercise_value = self.model.payoff(t, S_paths[:, t])

            if t < T:
                # Compute continuation value estimate
                basis = self.basis_functions(S_paths[:, t])
                continuation_estimate = basis @ coefficients[t]

                # Stop if exercise value >= continuation estimate (eq. 16)
                should_stop = (exercise_value >= continuation_estimate) & (~stopped)
            else:
                # At terminal time, always exercise if ITM
                should_stop = ~stopped

            payoffs = np.where(should_stop, exercise_value, payoffs)
            stopped = stopped | should_stop

        return np.mean(payoffs)

    def get_stopping_rule(self, coefficients: np.ndarray) -> Callable:
        """
        Return a function that implements the stopping rule τ (eq. 16):
        τ = min{t ∈ J | g(X_t, Y_t) >= C̃_t(X_t, Y_t)}

        This is used in Algorithm 3 for nested simulation.
        """
        def should_stop(t: int, S: np.ndarray) -> np.ndarray:
            """Returns True if should stop at time t given asset price S."""
            if t >= self.model.T:
                return np.ones(len(S), dtype=bool)

            exercise_value = self.model.payoff(t, S)
            basis = self.basis_functions(S)
            continuation_estimate = basis @ coefficients[t]

            return exercise_value >= continuation_estimate

        return should_stop


# =============================================================================
# ALGORITHM 3: NESTED SIMULATION (Section III-B, page 3)
# =============================================================================

class NestedSimulation:
    """
    Algorithm 3: Estimation of Δ^m_t using nested simulation.

    Computes the approximate martingale difference (eq. 14):
    Δ^m_t = E[g(X_τt, Y_τt) | π^m_t, y_t] - E[g(X_τt, Y_τt) | π^m_{t-1}, y_{t-1}]

    where τ_t is the t-indexed stopping time associated with τ.
    """

    def __init__(self, model: StochasticVolatilityModel, l: int, seed: int = None):
        """
        Parameters:
            model: the stochastic volatility model
            l: number of subpaths per particle for nested simulation
        """
        self.model = model
        self.l = l
        self.rng = default_rng(seed)

    def estimate_martingale_difference(self, t: int,
                                       particles_prev: np.ndarray, S_prev: float,
                                       particles_curr: np.ndarray, S_curr: float,
                                       should_stop: Callable) -> float:
        """
        Algorithm 3: Estimate Δ^m_t = G^{m,l}_{t,t} - G^{m,l}_{t-1,t}

        Parameters:
            t: current time index
            particles_prev: particles at time t-1 (π^m_{t-1})
            S_prev: observed asset price at t-1
            particles_curr: particles at time t (π^m_t)
            S_curr: observed asset price at t
            should_stop: stopping rule function from LSMC

        Returns:
            Δ̃^m_t: estimated martingale difference
        """
        m = len(particles_curr)

        # Step 1-2: Estimate E[g(X_τt, Y_τt) | π^m_{t-1}, y_{t-1}]
        G_t_minus_1 = self._estimate_expected_payoff_from_prev(
            t, particles_prev, S_prev, should_stop
        )

        # Step 3-4: Estimate E[g(X_τt, Y_τt) | π^m_t, y_t]
        G_t = self._estimate_expected_payoff_from_curr(
            t, particles_curr, S_curr, should_stop
        )

        # Step 5: Δ̃^m_t = G^{m,l}_{t,t} - G^{m,l}_{t-1,t}
        return G_t - G_t_minus_1

    def _estimate_expected_payoff_from_prev(self, t: int, particles: np.ndarray,
                                            S_tm1: float, should_stop: Callable) -> float:
        """
        Steps 1-2 of Algorithm 3:
        Estimate E[g(X_{tau_t}, Y_{tau_t}) | pi^m_{t-1}, y_{t-1}]

        For each particle x^{(i)}_{t-1}, simulate l subpaths starting from (x_{t-1}, y_{t-1}),
        advance one step to time t, then apply the (LSMC) stopping rule from time t onward.

        Fixed version:
        - Properly resets state variables at the start of each subpath
        - Uses own RNG to avoid dependence with outer path/particle filter
        """
        m = len(particles)
        b = np.zeros(m)

        for i in range(m):
            payoffs = np.zeros(self.l)

            for j in range(self.l):
                # --- Start subpath fresh from (t-1) conditioning state ---
                x = particles[i]      # X_{t-1}
                s = S_tm1             # S_{t-1} = y_{t-1}

                # Step to time t (use own RNG for independence)
                x = self.model.simulate_hidden_state(np.array([x]), rng=self.rng)[0]
                s = self.model.simulate_observation(np.array([x]), np.array([s]), rng=self.rng)[0]

                # Now tau_t is the first stopping time >= t
                for k in range(t, self.model.T + 1):
                    # At time k we are currently at (x, s)
                    if should_stop(k, np.array([s]))[0] or k == self.model.T:
                        payoffs[j] = self.model.payoff(k, np.array([s]))[0]
                        break

                    # Otherwise advance one step to k+1
                    x = self.model.simulate_hidden_state(np.array([x]), rng=self.rng)[0]
                    s = self.model.simulate_observation(np.array([x]), np.array([s]), rng=self.rng)[0]

            b[i] = np.mean(payoffs)

        # G^{m,l}_{t-1,t} = (1/m) * Σ b_i
        return float(np.mean(b))

    def _estimate_expected_payoff_from_curr(self, t: int, particles: np.ndarray,
                                            S_t: float, should_stop: Callable) -> float:
        """
        Steps 3-4 of Algorithm 3:
        Estimate E[g(X_{tau_t}, Y_{tau_t}) | pi^m_t, y_t]

        For each particle x^{(i)}_t, if stop at t then payoff is immediate.
        Else simulate forward and stop at first k >= t satisfying the stopping rule.

        Fixed version:
        - Properly resets state variables at the start of each subpath
        - Uses own RNG to avoid dependence with outer path/particle filter
        """
        m = len(particles)
        b_tilde = np.zeros(m)

        for i in range(m):
            # If stopping region at t, take immediate payoff
            if should_stop(t, np.array([S_t]))[0] or t == self.model.T:
                b_tilde[i] = self.model.payoff(t, np.array([S_t]))[0]
                continue

            payoffs = np.zeros(self.l)
            for j in range(self.l):
                # --- Start subpath fresh from (t) conditioning state ---
                x = particles[i]   # X_t
                s = S_t            # S_t = y_t

                for k in range(t + 1, self.model.T + 1):
                    # Advance to time k (use own RNG for independence)
                    x = self.model.simulate_hidden_state(np.array([x]), rng=self.rng)[0]
                    s = self.model.simulate_observation(np.array([x]), np.array([s]), rng=self.rng)[0]

                    if should_stop(k, np.array([s]))[0] or k == self.model.T:
                        payoffs[j] = self.model.payoff(k, np.array([s]))[0]
                        break

            b_tilde[i] = np.mean(payoffs)

        # G^{m,l}_{t,t} = (1/m) * Σ b̃_i
        return float(np.mean(b_tilde))


# =============================================================================
# ALGORITHM 1: FILTERING-BASED MARTINGALE DUALITY APPROACH (Section III)
# =============================================================================

class FilteringBasedDuality:
    """
    Algorithm 1: Filtering-Based Martingale Duality Approach

    This is the main algorithm that combines:
    - Particle filtering (Algorithm 2)
    - LSMC for suboptimal stopping policy
    - Nested simulation (Algorithm 3)

    to compute an asymptotic upper bound on V_0(π_0, y_0).

    From Theorem 1, any F^Y_t-adapted martingale {M_t} gives an upper bound:
    V_0 <= E[max_{t∈J} {g̃(Π_t, Y_t) - M_t}]
    """

    def __init__(self, model: StochasticVolatilityModel,
                 N: int = 500, m: int = 500, l: int = 10,
                 seed: int = None):
        """
        Parameters (from Section V):
            model: the stochastic volatility model
            N: number of sample paths for outer simulation
            m: number of particles for particle filtering
            l: number of subpaths for nested simulation
        """
        self.model = model
        self.N = N
        self.m = m
        self.l = l
        self.seed = seed
        self.rng = default_rng(seed)

    def compute_upper_bound(self, coefficients: np.ndarray,
                           verbose: bool = True) -> Tuple[float, float]:
        """
        Algorithm 1: Main procedure for computing upper bound.

        Parameters:
            coefficients: LSMC regression coefficients defining stopping rule
            verbose: whether to print progress

        Returns:
            upper_bound: V^τ_N, the asymptotic upper bound on V_0
            std_error: standard error of the estimate
        """
        lsmc = LSMC(self.model)
        should_stop = lsmc.get_stopping_rule(coefficients)

        V_samples = np.zeros(self.N)

        for k in range(self.N):
            if verbose and (k + 1) % 100 == 0:
                print(f"  Processing path {k+1}/{self.N}")

            # Generate observation path (S_0:T)
            X_path, S_path = self.model.generate_path()

            # Run particle filtering (Algorithm 2)
            pf = ParticleFilter(self.model, self.m,
                               seed=self.seed + k if self.seed else None)
            particles_history = pf.filter_path(S_path)

            # Compute martingale differences (Algorithm 3)
            ns = NestedSimulation(self.model, self.l,
                                 seed=self.seed + k + self.N if self.seed else None)

            M_t = 0  # M_0 = 0
            max_value = -np.inf

            for t in range(1, self.model.T + 1):
                # Compute Δ̃^m_t using nested simulation
                delta_t = ns.estimate_martingale_difference(
                    t,
                    particles_history[t-1], S_path[t-1],
                    particles_history[t], S_path[t],
                    should_stop
                )

                # M̃^m_t = Δ̃^m_1 + ... + Δ̃^m_t (eq. 13)
                M_t += delta_t

                # Compute g̃(π^m_t, y_t) = E[g(X_t, Y_t) | F^Y_t]
                # For put option, this is just the payoff at observed S_t
                g_tilde = self.model.payoff(t, np.array([S_path[t]]))[0]

                # Track max_{t∈J} {g̃(π^m_t, y_t) - M̃^m_t}
                max_value = max(max_value, g_tilde - M_t)

            V_samples[k] = max_value

        # V^τ_N = (1/N) * Σ V^(k) (Step 2 of Algorithm 1)
        upper_bound = np.mean(V_samples)
        std_error = np.std(V_samples) / np.sqrt(self.N)

        return upper_bound, std_error


# =============================================================================
# MAIN: REPLICATE TABLE II RESULTS
# =============================================================================

def run_single_experiment(param_set: int, n_runs: int = 20, seed: int = 42):
    """
    Run a single experiment from Table II.

    Parameters from Table II:
    - r = 0.05, K = 40, δ = 0.1, T = 10, S_0 = 36, X_0 = θ
    """
    # Parameter sets from Table I
    param_sets = {
        1: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 0.3},
        2: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 1.0},
        3: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 0.3},
        4: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 1.0},
        5: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 0.3},
        6: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 1.0},
        7: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 0.3},
        8: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 1.0},
        9: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 0.3},
        10: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 1.0},
    }

    params = param_sets[param_set]

    # Fixed parameters from Table II
    r = 0.05
    K = 40
    delta = 0.1
    T = 10
    S0 = 36
    X0 = params['theta']

    print(f"\n{'='*60}")
    print(f"Parameter Set {param_set}")
    print(f"(θ, λ, γ) = ({params['theta']:.4f}, {params['lam']}, {params['gamma']})")
    print(f"μ = {params['mu']}")
    print(f"{'='*60}")

    lb_results = []
    ub_results = []

    for run in range(n_runs):
        print(f"\nRun {run + 1}/{n_runs}")

        # Create model
        model = StochasticVolatilityModel(
            r=r, K=K, delta=delta, T=T,
            theta=params['theta'], lam=params['lam'],
            gamma=params['gamma'], mu=params['mu'],
            S0=S0, X0=X0, seed=seed + run * 1000
        )

        # Step 1: Fit LSMC to get suboptimal policy and lower bound
        print("  Fitting LSMC...")
        lsmc = LSMC(model, seed=seed + run * 1000 + 1)
        coefficients, lb = lsmc.fit(N_paths=50000)
        lb_results.append(lb)
        print(f"  Lower bound (LB): {lb:.4f}")

        # Step 2: Compute upper bound using filtering-based duality
        print("  Computing upper bound...")
        fbd = FilteringBasedDuality(
            model, N=500, m=500, l=10,
            seed=seed + run * 1000 + 2
        )
        ub, ub_se = fbd.compute_upper_bound(coefficients, verbose=False)
        ub_results.append(ub)
        print(f"  Upper bound (UB): {ub:.4f}")

    # Compute statistics
    lb_mean = np.mean(lb_results)
    lb_se = np.std(lb_results) / np.sqrt(n_runs)
    ub_mean = np.mean(ub_results)
    ub_se = np.std(ub_results) / np.sqrt(n_runs)

    print(f"\n{'='*60}")
    print(f"RESULTS FOR PARAMETER SET {param_set}")
    print(f"{'='*60}")
    print(f"Lower Bound (LB): {lb_mean:.3f} ({lb_se:.3f})")
    print(f"Upper Bound (UB): {ub_mean:.3f} ({ub_se:.3f})")
    print(f"Gap: {ub_mean - lb_mean:.3f}")

    return lb_mean, lb_se, ub_mean, ub_se


def run_quick_test():
    """
    Quick test with reduced parameters to verify implementation works.
    """
    print("Running quick test...")

    # Use parameter set 1 with reduced computation
    params = {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 0.3}

    model = StochasticVolatilityModel(
        r=0.05, K=40, delta=0.1, T=10,
        theta=params['theta'], lam=params['lam'],
        gamma=params['gamma'], mu=params['mu'],
        S0=36, X0=params['theta'], seed=42
    )

    # Reduced LSMC paths
    print("Fitting LSMC with 10000 paths...")
    lsmc = LSMC(model, seed=42)
    coefficients, lb = lsmc.fit(N_paths=10000)
    print(f"Lower bound: {lb:.4f}")

    # Reduced duality computation
    print("Computing upper bound with N=50, m=100, l=5...")
    fbd = FilteringBasedDuality(model, N=50, m=100, l=5, seed=43)
    ub, ub_se = fbd.compute_upper_bound(coefficients, verbose=True)
    print(f"Upper bound: {ub:.4f} (SE: {ub_se:.4f})")

    print("\nQuick test completed!")
    print(f"LB: {lb:.4f}, UB: {ub:.4f}, Gap: {ub - lb:.4f}")

    return lb, ub


def run_all_parameter_sets(n_paths_lsmc=50000, N=500, m=500, l=10, seed=42,
                          output_file="results.txt"):
    """
    Run experiments for all 10 parameter sets from Table II.
    Saves results to output_file (overwrites if exists).
    Returns a dictionary with results for each parameter set.

    Parameters match Table I and Table II from the paper:
    - r = 0.05 (interest rate)
    - K = 40 (strike price)
    - δ = 0.1 (time step)
    - T = 10 (number of exercise opportunities)
    - S0 = 36 (initial asset price)
    - X0 = θ (initial log-volatility)
    """
    # Parameter sets from Table I (exactly as in the paper)
    param_sets = {
        1: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 0.3},
        2: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 1.0},
        3: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 0.3},
        4: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 1.0},
        5: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 0.3},
        6: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 1.0},
        7: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 0.3},
        8: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 1.0},
        9: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 0.3},
        10: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 1.0},
    }

    # Paper's Table II values for comparison
    paper_values = {
        1: {'LB': 3.820, 'UB': 3.820},
        2: {'LB': 3.853, 'UB': 3.887},
        3: {'LB': 3.892, 'UB': 4.019},
        4: {'LB': 5.009, 'UB': 5.216},
        5: {'LB': 3.881, 'UB': 3.898},
        6: {'LB': 4.842, 'UB': 4.935},
        7: {'LB': 3.869, 'UB': 3.870},
        8: {'LB': 4.632, 'UB': 4.653},
        9: {'LB': 4.010, 'UB': 4.022},
        10: {'LB': 5.881, 'UB': 5.902},
    }

    results = {}

    for i, params in param_sets.items():
        print(f"\nParameter Set {i}/10: (θ={params['theta']:.2f}, λ={params['lam']}, γ={params['gamma']}, μ={params['mu']})")

        model = StochasticVolatilityModel(
            r=0.05, K=40, delta=0.1, T=10,
            theta=params['theta'], lam=params['lam'],
            gamma=params['gamma'], mu=params['mu'],
            S0=36, X0=params['theta'], seed=seed+i
        )

        # LSMC Lower Bound (as in paper Section V)
        lsmc = LSMC(model, seed=seed+i)
        coefficients, lb = lsmc.fit(N_paths=n_paths_lsmc)
        print(f"  LB: {lb:.4f} (Paper: {paper_values[i]['LB']:.3f})")

        # Upper Bound using filtering-based duality (Algorithm 1)
        fbd = FilteringBasedDuality(model, N=N, m=m, l=l, seed=seed+i+100)
        ub, ub_se = fbd.compute_upper_bound(coefficients, verbose=False)
        print(f"  UB: {ub:.4f} (Paper: {paper_values[i]['UB']:.3f})")

        results[i] = {
            'LB': lb, 'UB': ub, 'UB_SE': ub_se,
            'Paper_LB': paper_values[i]['LB'],
            'Paper_UB': paper_values[i]['UB'],
            'params': params
        }

    # Save results to file (overwrites existing file)
    save_results_to_file(results, param_sets, output_file)

    return results


# =============================================================================
# TWO-ASSET MODEL FOR TABLE III (Section V)
# =============================================================================

class StochasticVolatilityModelTwoAsset:
    """
    Extension of the stochastic volatility model to TWO assets.
    Used for Table III: American put on the minimum of two assets.

    Each asset i (i=1,2) has:
    - Hidden state X^i_t (log-volatility)
    - Observed price S^i_t

    Payoff: g(t, S_t) = max{exp(-rδt) * (K - min(S^1_t, S^2_t)), 0}
    """

    def __init__(self, r: float, K: float, delta: float, T: int,
                 theta: float, lam: float, gamma: float, mu: float,
                 S0: Tuple[float, float], X0: Tuple[float, float] = None,
                 seed: int = None):
        """
        Parameters (same as single asset, but S0 and X0 are 2D):
            S0: tuple (S0_1, S0_2) initial asset prices
            X0: tuple (X0_1, X0_2) initial log-volatilities (defaults to (theta, theta))
        """
        self.r = r
        self.K = K
        self.delta = delta
        self.T = T
        self.theta = theta
        self.lam = lam
        self.gamma = gamma
        self.mu = mu
        self.S0 = np.array(S0)
        self.X0 = np.array(X0) if X0 is not None else np.array([theta, theta])
        self.n_assets = 2

        # Precompute constants
        self.exp_neg_lam_delta = np.exp(-lam * delta)
        self.one_minus_exp = 1 - self.exp_neg_lam_delta
        self.vol_coeff = gamma * np.sqrt((1 - np.exp(-2 * lam * delta)) / (2 * lam))

        self.rng = default_rng(seed)

    def simulate_hidden_state(self, X_prev: np.ndarray, rng=None) -> np.ndarray:
        """
        Simulate X^i_{t+1} for both assets (independent OU processes).
        X_prev shape: (N, 2) or (2,)
        """
        if rng is None:
            rng = self.rng
        if X_prev.ndim == 1:
            X_prev = X_prev.reshape(1, -1)
        N = X_prev.shape[0]

        Z2 = rng.normal(0, self.mu, size=(N, 2))
        X_next = (X_prev * self.exp_neg_lam_delta +
                  self.theta * self.one_minus_exp +
                  self.vol_coeff * Z2)
        return X_next.squeeze()

    def simulate_observation(self, X_next: np.ndarray, S_prev: np.ndarray, rng=None) -> np.ndarray:
        """
        Simulate S^i_{t+1} for both assets.
        """
        if rng is None:
            rng = self.rng
        if X_next.ndim == 1:
            X_next = X_next.reshape(1, -1)
            S_prev = S_prev.reshape(1, -1)
        N = X_next.shape[0]

        sigma = np.exp(X_next)
        Z1 = rng.normal(0, 1, size=(N, 2))

        drift = (self.r - 0.5 * sigma**2) * self.delta
        diffusion = sigma * self.mu * np.sqrt(self.delta) * Z1
        S_next = S_prev * np.exp(drift + diffusion)
        return S_next.squeeze()

    def observation_likelihood(self, S_next: np.ndarray, X_next: np.ndarray,
                               S_prev: np.ndarray) -> np.ndarray:
        """
        Compute p(S_t | X_t, S_{t-1}) for particle filtering.
        Product of independent likelihoods for each asset.
        """
        if X_next.ndim == 1:
            X_next = X_next.reshape(1, -1)
            S_next = S_next.reshape(1, -1)
            S_prev = S_prev.reshape(1, -1)

        sigma = np.exp(X_next)
        variance = sigma**2 * self.delta * self.mu**2

        log_ratio = np.log(S_next / S_prev)
        mean = (self.r - 0.5 * sigma**2) * self.delta

        # Product of likelihoods for both assets
        likelihood = np.prod(
            (1.0 / (S_next * np.sqrt(2 * np.pi * variance))) *
            np.exp(-0.5 * (log_ratio - mean)**2 / variance),
            axis=1
        )
        return likelihood.squeeze()

    def payoff(self, t: int, S: np.ndarray) -> np.ndarray:
        """
        Put option on minimum of two assets:
        g(t, S_t) = max{exp(-rδt) * (K - min(S^1_t, S^2_t)), 0}
        """
        if S.ndim == 1:
            S = S.reshape(1, -1)
        discount = np.exp(-self.r * self.delta * t)
        S_min = np.min(S, axis=1)
        return np.maximum(discount * (self.K - S_min), 0)

    def generate_path(self) -> Tuple[np.ndarray, np.ndarray]:
        """Generate single path. Returns X (T+1, 2), S (T+1, 2)."""
        X = np.zeros((self.T + 1, 2))
        S = np.zeros((self.T + 1, 2))
        X[0] = self.X0
        S[0] = self.S0

        for t in range(self.T):
            X[t+1] = self.simulate_hidden_state(X[t])
            S[t+1] = self.simulate_observation(X[t+1], S[t])

        return X, S

    def generate_paths(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """Generate N paths. Returns X (N, T+1, 2), S (N, T+1, 2)."""
        X = np.zeros((N, self.T + 1, 2))
        S = np.zeros((N, self.T + 1, 2))
        X[:, 0] = self.X0
        S[:, 0] = self.S0

        for t in range(self.T):
            X[:, t+1] = self.simulate_hidden_state(X[:, t])
            S[:, t+1] = self.simulate_observation(X[:, t+1], S[:, t])

        return X, S


class LSMCTwoAsset:
    """
    LSMC for two-asset American put option.

    Basis functions H2 from Section V:
    H2 = {L0(S1), L0²(S1), L0(S2), L0²(S2), L0(S1)L0(S2), L2(S1,S2), L2²(S1,S2), 1}
    where L0(x) = x, L2(x,y) = max{K - min{x,y}, 0}
    """

    def __init__(self, model: StochasticVolatilityModelTwoAsset, seed: int = None):
        self.model = model
        self.rng = default_rng(seed)

    def basis_functions(self, S: np.ndarray) -> np.ndarray:
        """
        Compute basis functions H2 for two assets.
        S shape: (N, 2)
        """
        if S.ndim == 1:
            S = S.reshape(1, -1)

        S1, S2 = S[:, 0], S[:, 1]
        L0_S1 = S1
        L0_S2 = S2
        L2 = np.maximum(self.model.K - np.minimum(S1, S2), 0)

        basis = np.column_stack([
            L0_S1,
            L0_S1**2,
            L0_S2,
            L0_S2**2,
            L0_S1 * L0_S2,
            L2,
            L2**2,
            np.ones(len(S1))
        ])
        return basis

    def fit(self, N_paths: int = 50000) -> Tuple[np.ndarray, float]:
        """Fit LSMC and return coefficients and lower bound."""
        X_paths, S_paths = self.model.generate_paths(N_paths)

        T = self.model.T
        n_basis = 8

        coefficients = np.zeros((T + 1, n_basis))
        cash_flows = self.model.payoff(T, S_paths[:, T])

        for t in range(T - 1, 0, -1):
            exercise_value = self.model.payoff(t, S_paths[:, t])
            itm = exercise_value > 0

            if np.sum(itm) > n_basis:
                discount = np.exp(-self.model.r * self.model.delta)
                continuation_value = discount * cash_flows[itm]

                basis = self.basis_functions(S_paths[itm, t])
                coeffs, _, _, _ = np.linalg.lstsq(basis, continuation_value, rcond=None)
                coefficients[t] = coeffs

                predicted_continuation = basis @ coeffs
                exercise = exercise_value[itm] >= predicted_continuation

                cash_flows[itm] = np.where(exercise, exercise_value[itm],
                                           discount * cash_flows[itm])

            otm = ~itm
            cash_flows[otm] = np.exp(-self.model.r * self.model.delta) * cash_flows[otm]

        lower_bound = self._evaluate_policy(coefficients, N_paths)
        return coefficients, lower_bound

    def _evaluate_policy(self, coefficients: np.ndarray, N_paths: int) -> float:
        """Evaluate policy on fresh paths."""
        _, S_paths = self.model.generate_paths(N_paths)
        T = self.model.T

        stopped = np.zeros(N_paths, dtype=bool)
        payoffs = np.zeros(N_paths)

        for t in range(1, T + 1):
            exercise_value = self.model.payoff(t, S_paths[:, t])

            if t < T:
                basis = self.basis_functions(S_paths[:, t])
                continuation_estimate = basis @ coefficients[t]
                should_stop = (exercise_value >= continuation_estimate) & (~stopped)
            else:
                should_stop = ~stopped

            payoffs = np.where(should_stop, exercise_value, payoffs)
            stopped = stopped | should_stop

        return np.mean(payoffs)

    def get_stopping_rule(self, coefficients: np.ndarray) -> Callable:
        """Return stopping rule function."""
        def should_stop(t: int, S: np.ndarray) -> np.ndarray:
            if S.ndim == 1:
                S = S.reshape(1, -1)
            if t >= self.model.T:
                return np.ones(len(S), dtype=bool)

            exercise_value = self.model.payoff(t, S)
            basis = self.basis_functions(S)
            continuation_estimate = basis @ coefficients[t]
            return exercise_value >= continuation_estimate

        return should_stop


class ParticleFilterTwoAsset:
    """Particle filter for two-asset model."""

    def __init__(self, model: StochasticVolatilityModelTwoAsset, m: int, seed: int = None):
        self.model = model
        self.m = m
        self.rng = default_rng(seed)

    def initialize(self) -> np.ndarray:
        """Initialize particles. Shape: (m, 2)"""
        return np.tile(self.model.X0, (self.m, 1))

    def update(self, particles_prev: np.ndarray, S_prev: np.ndarray,
               S_curr: np.ndarray) -> np.ndarray:
        """Update particles given new observation."""
        particles_pred = self.model.simulate_hidden_state(particles_prev)

        S_prev_tiled = np.tile(S_prev, (self.m, 1))
        S_curr_tiled = np.tile(S_curr, (self.m, 1))

        likelihoods = self.model.observation_likelihood(S_curr_tiled, particles_pred, S_prev_tiled)
        weights = likelihoods / (np.sum(likelihoods) + 1e-300)

        indices = self.rng.choice(self.m, size=self.m, replace=True, p=weights)
        return particles_pred[indices]

    def filter_path(self, S_path: np.ndarray) -> List[np.ndarray]:
        """Run particle filtering on observation path. S_path shape: (T+1, 2)"""
        particles_history = []
        particles = self.initialize()
        particles_history.append(particles.copy())

        for t in range(1, len(S_path)):
            particles = self.update(particles, S_path[t-1], S_path[t])
            particles_history.append(particles.copy())

        return particles_history


class NestedSimulationTwoAsset:
    """Nested simulation for two-asset model."""

    def __init__(self, model: StochasticVolatilityModelTwoAsset, l: int, seed: int = None):
        self.model = model
        self.l = l
        self.rng = default_rng(seed)

    def estimate_martingale_difference(self, t: int,
                                       particles_prev: np.ndarray, S_prev: np.ndarray,
                                       particles_curr: np.ndarray, S_curr: np.ndarray,
                                       should_stop: Callable) -> float:
        """Estimate martingale difference for two-asset model."""
        G_prev = self._estimate_from_prev(t, particles_prev, S_prev, should_stop)
        G_curr = self._estimate_from_curr(t, particles_curr, S_curr, should_stop)
        return G_curr - G_prev

    def _estimate_from_prev(self, t: int, particles: np.ndarray,
                            S_tm1: np.ndarray, should_stop: Callable) -> float:
        """
        Estimate E[g(X_{tau_t}, Y_{tau_t}) | pi^m_{t-1}, y_{t-1}]
        Fixed version: properly resets state at the start of each subpath.
        """
        m = len(particles)
        b = np.zeros(m)

        for i in range(m):
            payoffs = np.zeros(self.l)
            for j in range(self.l):
                # --- Start subpath fresh from (t-1) conditioning state ---
                x = particles[i].copy()  # X_{t-1}
                s = S_tm1.copy()         # S_{t-1} = y_{t-1}

                # Step to time t (use own RNG for independence)
                x = self.model.simulate_hidden_state(x, rng=self.rng)
                s = self.model.simulate_observation(x, s, rng=self.rng)

                # Now tau_t is the first stopping time >= t
                for k in range(t, self.model.T + 1):
                    if should_stop(k, s)[0] or k == self.model.T:
                        payoffs[j] = self.model.payoff(k, s)[0]
                        break

                    # Advance one step to k+1
                    x = self.model.simulate_hidden_state(x, rng=self.rng)
                    s = self.model.simulate_observation(x, s, rng=self.rng)

            b[i] = np.mean(payoffs)
        return float(np.mean(b))

    def _estimate_from_curr(self, t: int, particles: np.ndarray,
                            S_t: np.ndarray, should_stop: Callable) -> float:
        """
        Estimate E[g(X_{tau_t}, Y_{tau_t}) | pi^m_t, y_t]
        Fixed version: properly resets state at the start of each subpath.
        """
        m = len(particles)
        b_tilde = np.zeros(m)

        for i in range(m):
            # If stopping region at t, take immediate payoff
            if should_stop(t, S_t)[0] or t == self.model.T:
                b_tilde[i] = self.model.payoff(t, S_t)[0]
                continue

            payoffs = np.zeros(self.l)
            for j in range(self.l):
                # --- Start subpath fresh from (t) conditioning state ---
                x = particles[i].copy()  # X_t
                s = S_t.copy()           # S_t = y_t

                for k in range(t + 1, self.model.T + 1):
                    # Advance to time k (use own RNG for independence)
                    x = self.model.simulate_hidden_state(x, rng=self.rng)
                    s = self.model.simulate_observation(x, s, rng=self.rng)

                    if should_stop(k, s)[0] or k == self.model.T:
                        payoffs[j] = self.model.payoff(k, s)[0]
                        break

            b_tilde[i] = np.mean(payoffs)
        return float(np.mean(b_tilde))


class FilteringBasedDualityTwoAsset:
    """Filtering-based duality for two-asset model."""

    def __init__(self, model: StochasticVolatilityModelTwoAsset,
                 N: int = 500, m: int = 500, l: int = 10, seed: int = None):
        self.model = model
        self.N = N
        self.m = m
        self.l = l
        self.seed = seed

    def compute_upper_bound(self, coefficients: np.ndarray,
                           verbose: bool = True) -> Tuple[float, float]:
        """Compute upper bound using Algorithm 1."""
        lsmc = LSMCTwoAsset(self.model)
        should_stop = lsmc.get_stopping_rule(coefficients)

        V_samples = np.zeros(self.N)

        for k in range(self.N):
            if verbose and (k + 1) % 50 == 0:
                print(f"  Processing path {k+1}/{self.N}")

            X_path, S_path = self.model.generate_path()

            pf = ParticleFilterTwoAsset(self.model, self.m,
                                        seed=self.seed + k if self.seed else None)
            particles_history = pf.filter_path(S_path)

            ns = NestedSimulationTwoAsset(self.model, self.l,
                                          seed=self.seed + k + self.N if self.seed else None)

            M_t = 0
            max_value = -np.inf

            for t in range(1, self.model.T + 1):
                delta_t = ns.estimate_martingale_difference(
                    t, particles_history[t-1], S_path[t-1],
                    particles_history[t], S_path[t], should_stop
                )
                M_t += delta_t
                g_tilde = self.model.payoff(t, S_path[t])[0]
                max_value = max(max_value, g_tilde - M_t)

            V_samples[k] = max_value

        return np.mean(V_samples), np.std(V_samples) / np.sqrt(self.N)


def run_table3_parameter_sets(n_paths_lsmc=50000, N=500, m=500, l=10, seed=42,
                              output_file="results.txt"):
    """
    Run experiments for Table III (two assets).
    Appends results to existing output_file.
    """
    param_sets = {
        1: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 0.3},
        2: {'theta': np.log(0.1), 'lam': 1.0, 'gamma': 1.0, 'mu': 1.0},
        3: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 0.3},
        4: {'theta': np.log(0.2), 'lam': 0.5, 'gamma': 1.0, 'mu': 1.0},
        5: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 0.3},
        6: {'theta': np.log(0.2), 'lam': 1.5, 'gamma': 1.0, 'mu': 1.0},
        7: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 0.3},
        8: {'theta': np.log(0.2), 'lam': 1.0, 'gamma': 0.5, 'mu': 1.0},
        9: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 0.3},
        10: {'theta': np.log(0.3), 'lam': 2.0, 'gamma': 0.3, 'mu': 1.0},
    }

    # Paper's Table III values
    paper_values = {
        1: {'LB': 4.027, 'UB': 4.032},
        2: {'LB': 5.004, 'UB': 5.147},
        3: {'LB': 5.274, 'UB': 5.378},
        4: {'LB': 8.045, 'UB': 8.171},
        5: {'LB': 4.641, 'UB': 4.782},
        6: {'LB': 7.531, 'UB': 7.638},
        7: {'LB': 4.429, 'UB': 4.456},
        8: {'LB': 6.984, 'UB': 7.042},
        9: {'LB': 5.417, 'UB': 5.428},
        10: {'LB': 9.084, 'UB': 9.130},
    }

    results = {}

    for i, params in param_sets.items():
        print(f"\nParameter Set {i}/10: (θ={params['theta']:.2f}, λ={params['lam']}, γ={params['gamma']}, μ={params['mu']})")

        model = StochasticVolatilityModelTwoAsset(
            r=0.05, K=40, delta=0.1, T=10,
            theta=params['theta'], lam=params['lam'],
            gamma=params['gamma'], mu=params['mu'],
            S0=(36, 36), X0=(params['theta'], params['theta']),
            seed=seed+i
        )

        lsmc = LSMCTwoAsset(model, seed=seed+i)
        coefficients, lb = lsmc.fit(N_paths=n_paths_lsmc)
        print(f"  LB: {lb:.4f} (Paper: {paper_values[i]['LB']:.3f})")

        fbd = FilteringBasedDualityTwoAsset(model, N=N, m=m, l=l, seed=seed+i+100)
        ub, ub_se = fbd.compute_upper_bound(coefficients, verbose=False)
        print(f"  UB: {ub:.4f} (Paper: {paper_values[i]['UB']:.3f})")

        results[i] = {
            'LB': lb, 'UB': ub, 'UB_SE': ub_se,
            'Paper_LB': paper_values[i]['LB'],
            'Paper_UB': paper_values[i]['UB'],
            'params': params
        }

    # Append to results file
    append_table3_results(results, param_sets, output_file)

    return results


def append_table3_results(results, param_sets, filename="results.txt"):
    """Append Table III results to existing file."""
    from datetime import datetime

    with open(filename, 'a') as f:
        f.write("\n\n")
        f.write("="*80 + "\n")
        f.write("TABLE III: American Put on MINIMUM of TWO Assets\n")
        f.write("="*80 + "\n\n")

        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Fixed Parameters (from Table III):\n")
        f.write("  r = 0.05, K = 40, δ = 0.1, T = 10\n")
        f.write("  S0 = (36, 36)^T (two assets)\n")
        f.write("  X0 = (θ, θ)^T\n")
        f.write("  Payoff: max{exp(-rδt) * (K - min(S1, S2)), 0}\n\n")

        f.write("-"*80 + "\n")
        f.write("RESULTS SUMMARY\n")
        f.write("-"*80 + "\n\n")

        f.write(f"{'Set':<4} {'θ':>8} {'λ':>6} {'γ':>6} {'μ':>6} | ")
        f.write(f"{'Our LB':>8} {'Paper LB':>10} | {'Our UB':>8} {'Paper UB':>10} | {'Gap':>6}\n")
        f.write("-"*90 + "\n")

        for i in sorted(results.keys()):
            r = results[i]
            p = param_sets[i]
            gap = r['UB'] - r['LB']
            f.write(f"{i:<4} {p['theta']:>8.3f} {p['lam']:>6.1f} {p['gamma']:>6.1f} {p['mu']:>6.1f} | ")
            f.write(f"{r['LB']:>8.4f} {r['Paper_LB']:>10.3f} | {r['UB']:>8.4f} {r['Paper_UB']:>10.3f} | {gap:>6.4f}\n")

        f.write("\n" + "="*80 + "\n")

    print(f"\nTable III results appended to: {filename}")


def save_results_to_file(results, param_sets, filename="results.txt"):
    """
    Save results to a text file for later reference.
    Overwrites the file if it exists.
    """
    from datetime import datetime

    with open(filename, 'w') as f:
        f.write("="*80 + "\n")
        f.write("REPLICATION OF TABLE II: Ye & Zhou (2012)\n")
        f.write("Optimal Stopping of Partially Observable Markov Processes\n")
        f.write("="*80 + "\n\n")

        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Fixed Parameters (from Table II):\n")
        f.write("  r = 0.05 (interest rate)\n")
        f.write("  K = 40 (strike price)\n")
        f.write("  δ = 0.1 (time step)\n")
        f.write("  T = 10 (exercise opportunities)\n")
        f.write("  S0 = 36 (initial asset price)\n")
        f.write("  X0 = θ (initial log-volatility)\n\n")

        f.write("-"*80 + "\n")
        f.write("RESULTS SUMMARY\n")
        f.write("-"*80 + "\n\n")

        # Header
        f.write(f"{'Set':<4} {'θ':>8} {'λ':>6} {'γ':>6} {'μ':>6} | ")
        f.write(f"{'Our LB':>8} {'Paper LB':>10} | {'Our UB':>8} {'Paper UB':>10} | {'Gap':>6}\n")
        f.write("-"*90 + "\n")

        # Data rows
        for i in sorted(results.keys()):
            r = results[i]
            p = param_sets[i]
            gap = r['UB'] - r['LB']
            f.write(f"{i:<4} {p['theta']:>8.3f} {p['lam']:>6.1f} {p['gamma']:>6.1f} {p['mu']:>6.1f} | ")
            f.write(f"{r['LB']:>8.4f} {r['Paper_LB']:>10.3f} | {r['UB']:>8.4f} {r['Paper_UB']:>10.3f} | {gap:>6.4f}\n")

        f.write("\n" + "="*80 + "\n")
        f.write("NOTES:\n")
        f.write("- LB = Lower Bound (from LSMC method)\n")
        f.write("- UB = Upper Bound (from filtering-based duality, Algorithm 1)\n")
        f.write("- Gap = UB - LB (smaller gap = tighter bounds)\n")
        f.write("- Paper values from Table II of Ye & Zhou (2012)\n")
        f.write("="*80 + "\n")

    print(f"\nResults saved to: {filename}")


# =============================================================================
# FULLY OBSERVABLE CASE: LSMC with additional basis functions
# =============================================================================

class LSMCFullyObservable:
    """
    LSMC for fully observable case (one asset).

    Uses extended basis functions H1 ∪ H1_add where:
    H1 = {L0(S), L0²(S), L1(S), L1²(S), L0(S)·L1(S), 1}
    H1_add = {L0(exp(X)), L0(exp(X))·L1(S)}

    where L0(x) = x, L1(x) = max{K - x, 0}
    """

    def __init__(self, model: StochasticVolatilityModel, seed: int = None):
        self.model = model
        self.rng = default_rng(seed)

    def basis_functions(self, S: np.ndarray, X: np.ndarray) -> np.ndarray:
        """
        Compute extended basis functions H1 ∪ H1_add.
        Includes volatility exp(X) in the basis.
        """
        L0_S = S
        L1_S = np.maximum(self.model.K - S, 0)
        sigma = np.exp(X)  # volatility = exp(X)

        # H1 (standard) + H1_add (volatility-dependent)
        basis = np.column_stack([
            L0_S,
            L0_S**2,
            L1_S,
            L1_S**2,
            L0_S * L1_S,
            np.ones_like(S),
            sigma,              # L0(exp(X))
            sigma * L1_S,       # L0(exp(X)) * L1(S)
        ])
        return basis

    def fit(self, N_paths: int = 50000) -> Tuple[np.ndarray, float]:
        """Fit LSMC with extended basis functions."""
        X_paths, S_paths = self.model.generate_paths(N_paths)

        T = self.model.T
        n_basis = 8  # 6 from H1 + 2 from H1_add

        coefficients = np.zeros((T + 1, n_basis))
        cash_flows = self.model.payoff(T, S_paths[:, T])
        stopping_times = np.full(N_paths, T)

        for t in range(T - 1, 0, -1):
            exercise_value = self.model.payoff(t, S_paths[:, t])
            itm = exercise_value > 0

            if np.sum(itm) > n_basis:
                discount = np.exp(-self.model.r * self.model.delta)
                continuation_value = discount * cash_flows[itm]

                # Use extended basis with volatility
                basis = self.basis_functions(S_paths[itm, t], X_paths[itm, t])
                coeffs, _, _, _ = np.linalg.lstsq(basis, continuation_value, rcond=None)
                coefficients[t] = coeffs

                predicted_continuation = basis @ coeffs
                exercise = exercise_value[itm] >= predicted_continuation

                cash_flows[itm] = np.where(exercise, exercise_value[itm],
                                           discount * cash_flows[itm])
                stopping_times[itm] = np.where(exercise, t, stopping_times[itm])

            otm = ~itm
            cash_flows[otm] = np.exp(-self.model.r * self.model.delta) * cash_flows[otm]

        lower_bound = self._evaluate_policy(coefficients, N_paths)
        return coefficients, lower_bound

    def _evaluate_policy(self, coefficients: np.ndarray, N_paths: int) -> float:
        """Evaluate policy on fresh paths."""
        X_paths, S_paths = self.model.generate_paths(N_paths)
        T = self.model.T

        stopped = np.zeros(N_paths, dtype=bool)
        payoffs = np.zeros(N_paths)

        for t in range(1, T + 1):
            exercise_value = self.model.payoff(t, S_paths[:, t])

            if t < T:
                basis = self.basis_functions(S_paths[:, t], X_paths[:, t])
                continuation_estimate = basis @ coefficients[t]
                should_stop = (exercise_value >= continuation_estimate) & (~stopped)
            else:
                should_stop = ~stopped

            payoffs = np.where(should_stop, exercise_value, payoffs)
            stopped = stopped | should_stop

        return np.mean(payoffs)

    def get_stopping_rule(self, coefficients: np.ndarray) -> Callable:
        """Return stopping rule that uses both S and X."""
        def should_stop(t: int, S: np.ndarray, X: np.ndarray) -> np.ndarray:
            if t >= self.model.T:
                return np.ones(len(S), dtype=bool)

            exercise_value = self.model.payoff(t, S)
            basis = self.basis_functions(S, X)
            continuation_estimate = basis @ coefficients[t]

            return exercise_value >= continuation_estimate

        return should_stop


class LSMCFullyObservableTwoAsset:
    """
    LSMC for fully observable case (two assets).

    Uses extended basis functions H2 ∪ H2_add where:
    H2 = {L0(S1), L0²(S1), L0(S2), L0²(S2), L0(S1)·L0(S2), L2(S1,S2), L2²(S1,S2), 1}
    H2_add = {L0(exp(X1)), L0²(exp(X1)), L0(exp(X2)), L0²(exp(X2)),
              L0(exp(X1))·L2(S1,S2), L0(exp(X2))·L2(S1,S2)}
    """

    def __init__(self, model: StochasticVolatilityModelTwoAsset, seed: int = None):
        self.model = model
        self.rng = default_rng(seed)

    def basis_functions(self, S: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Compute extended basis functions H2 ∪ H2_add."""
        if S.ndim == 1:
            S = S.reshape(1, -1)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        S1, S2 = S[:, 0], S[:, 1]
        sigma1, sigma2 = np.exp(X[:, 0]), np.exp(X[:, 1])
        L2 = np.maximum(self.model.K - np.minimum(S1, S2), 0)

        # H2 (standard) + H2_add (volatility-dependent)
        basis = np.column_stack([
            S1,
            S1**2,
            S2,
            S2**2,
            S1 * S2,
            L2,
            L2**2,
            np.ones(len(S1)),
            sigma1,             # L0(exp(X1))
            sigma1**2,          # L0²(exp(X1))
            sigma2,             # L0(exp(X2))
            sigma2**2,          # L0²(exp(X2))
            sigma1 * L2,        # L0(exp(X1)) * L2(S1,S2)
            sigma2 * L2,        # L0(exp(X2)) * L2(S1,S2)
        ])
        return basis

    def fit(self, N_paths: int = 50000) -> Tuple[np.ndarray, float]:
        """Fit LSMC with extended basis functions."""
        X_paths, S_paths = self.model.generate_paths(N_paths)

        T = self.model.T
        n_basis = 14  # 8 from H2 + 6 from H2_add

        coefficients = np.zeros((T + 1, n_basis))
        cash_flows = self.model.payoff(T, S_paths[:, T])

        for t in range(T - 1, 0, -1):
            exercise_value = self.model.payoff(t, S_paths[:, t])
            itm = exercise_value > 0

            if np.sum(itm) > n_basis:
                discount = np.exp(-self.model.r * self.model.delta)
                continuation_value = discount * cash_flows[itm]

                basis = self.basis_functions(S_paths[itm, t], X_paths[itm, t])
                coeffs, _, _, _ = np.linalg.lstsq(basis, continuation_value, rcond=None)
                coefficients[t] = coeffs

                predicted_continuation = basis @ coeffs
                exercise = exercise_value[itm] >= predicted_continuation

                cash_flows[itm] = np.where(exercise, exercise_value[itm],
                                           discount * cash_flows[itm])

            otm = ~itm
            cash_flows[otm] = np.exp(-self.model.r * self.model.delta) * cash_flows[otm]

        lower_bound = self._evaluate_policy(coefficients, N_paths)
        return coefficients, lower_bound

    def _evaluate_policy(self, coefficients: np.ndarray, N_paths: int) -> float:
        """Evaluate policy on fresh paths."""
        X_paths, S_paths = self.model.generate_paths(N_paths)
        T = self.model.T

        stopped = np.zeros(N_paths, dtype=bool)
        payoffs = np.zeros(N_paths)

        for t in range(1, T + 1):
            exercise_value = self.model.payoff(t, S_paths[:, t])

            if t < T:
                basis = self.basis_functions(S_paths[:, t], X_paths[:, t])
                continuation_estimate = basis @ coefficients[t]
                should_stop = (exercise_value >= continuation_estimate) & (~stopped)
            else:
                should_stop = ~stopped

            payoffs = np.where(should_stop, exercise_value, payoffs)
            stopped = stopped | should_stop

        return np.mean(payoffs)

    def get_stopping_rule(self, coefficients: np.ndarray) -> Callable:
        """Return stopping rule that uses both S and X."""
        def should_stop(t: int, S: np.ndarray, X: np.ndarray) -> np.ndarray:
            if S.ndim == 1:
                S = S.reshape(1, -1)
            if X.ndim == 1:
                X = X.reshape(1, -1)
            if t >= self.model.T:
                return np.ones(len(S), dtype=bool)

            exercise_value = self.model.payoff(t, S)
            basis = self.basis_functions(S, X)
            continuation_estimate = basis @ coefficients[t]

            return exercise_value >= continuation_estimate

        return should_stop


# =============================================================================
# FULLY OBSERVABLE CASE: Primal-Dual Upper Bound (no particle filtering)
# =============================================================================

class PrimalDualFullyObservable:
    """
    Primal-Dual method for fully observable case (one asset).

    This computes the upper bound when volatility X is directly observable.
    No particle filtering is needed since we know X exactly.

    The martingale difference is:
    Δ_t = E[g(τ_t) | X_t, S_t] - E[g(τ_t) | X_{t-1}, S_{t-1}]

    From paper: uses N=500 paths and m*l=5000 subpaths for nested simulation.
    """

    def __init__(self, model: StochasticVolatilityModel, N: int = 500,
                 n_subpaths: int = 5000, seed: int = None):
        self.model = model
        self.N = N
        self.n_subpaths = n_subpaths  # Paper uses m*l = 500*10 = 5000
        self.seed = seed
        self.rng = default_rng(seed)

    def compute_upper_bound(self, coefficients: np.ndarray,
                           use_full_stopping_rule: bool = False,
                           full_coefficients: np.ndarray = None,
                           verbose: bool = False) -> Tuple[float, float]:
        """
        Compute upper bound using primal-dual method.

        Args:
            coefficients: LSMC coefficients (from partially observable LSMC)
            use_full_stopping_rule: If True, use fully observable stopping rule
            full_coefficients: Coefficients for fully observable LSMC (required if use_full_stopping_rule=True)
            verbose: Print progress

        Returns:
            upper_bound: The computed upper bound
            std_error: Standard error of the estimate
        """
        # Create stopping rule
        if use_full_stopping_rule:
            lsmc_full = LSMCFullyObservable(self.model)
            should_stop = lsmc_full.get_stopping_rule(full_coefficients)
        else:
            # Use partially observable stopping rule (only depends on S)
            lsmc = LSMC(self.model)
            should_stop_partial = lsmc.get_stopping_rule(coefficients)
            # Wrap to accept X argument (but ignore it)
            def should_stop(t, S, X):
                return should_stop_partial(t, S)

        V_samples = np.zeros(self.N)

        for k in range(self.N):
            if verbose and (k + 1) % 100 == 0:
                print(f"  Processing path {k+1}/{self.N}")

            # Generate path (we observe both X and S)
            X_path, S_path = self.model.generate_path()

            # Compute martingale differences using nested simulation
            M_t = 0
            max_value = -np.inf

            for t in range(1, self.model.T + 1):
                # Compute Δ_t = E[g(τ_t)|X_t,S_t] - E[g(τ_t)|X_{t-1},S_{t-1}]
                delta_t = self._compute_martingale_diff(
                    t, X_path[t-1], S_path[t-1], X_path[t], S_path[t],
                    should_stop, use_full_stopping_rule
                )
                M_t += delta_t

                g_t = self.model.payoff(t, np.array([S_path[t]]))[0]
                max_value = max(max_value, g_t - M_t)

            V_samples[k] = max_value

        return np.mean(V_samples), np.std(V_samples) / np.sqrt(self.N)

    def _compute_martingale_diff(self, t: int, X_prev: float, S_prev: float,
                                  X_curr: float, S_curr: float,
                                  should_stop: Callable,
                                  use_full_rule: bool) -> float:
        """Compute martingale difference using nested simulation."""
        # E[g(τ_t) | X_{t-1}, S_{t-1}]
        G_prev = self._estimate_from_state(t, X_prev, S_prev, should_stop,
                                           use_full_rule, from_prev=True)
        # E[g(τ_t) | X_t, S_t]
        G_curr = self._estimate_from_state(t, X_curr, S_curr, should_stop,
                                           use_full_rule, from_prev=False)
        return G_curr - G_prev

    def _estimate_from_state(self, t: int, X: float, S: float,
                              should_stop: Callable, use_full_rule: bool,
                              from_prev: bool) -> float:
        """
        Estimate E[g(τ_t) | X, S] using nested simulation.

        If from_prev=True, we're at t-1 and need to first step to t.
        If from_prev=False, we're at t and start from there.
        """
        payoffs = np.zeros(self.n_subpaths)

        for j in range(self.n_subpaths):
            x, s = X, S

            if from_prev:
                # Step from t-1 to t first
                x = self.model.simulate_hidden_state(np.array([x]), rng=self.rng)[0]
                s = self.model.simulate_observation(np.array([x]), np.array([s]), rng=self.rng)[0]
                start_time = t
            else:
                start_time = t

            # Check if we stop immediately
            if use_full_rule:
                stop_now = should_stop(start_time, np.array([s]), np.array([x]))[0]
            else:
                stop_now = should_stop(start_time, np.array([s]), np.array([x]))[0]

            if stop_now or start_time == self.model.T:
                payoffs[j] = self.model.payoff(start_time, np.array([s]))[0]
                continue

            # Simulate forward until stopping
            for k in range(start_time + 1, self.model.T + 1):
                x = self.model.simulate_hidden_state(np.array([x]), rng=self.rng)[0]
                s = self.model.simulate_observation(np.array([x]), np.array([s]), rng=self.rng)[0]

                if use_full_rule:
                    stop_now = should_stop(k, np.array([s]), np.array([x]))[0]
                else:
                    stop_now = should_stop(k, np.array([s]), np.array([x]))[0]

                if stop_now or k == self.model.T:
                    payoffs[j] = self.model.payoff(k, np.array([s]))[0]
                    break

        return np.mean(payoffs)


class PrimalDualFullyObservableTwoAsset:
    """
    Primal-Dual method for fully observable case (two assets).
    """

    def __init__(self, model: StochasticVolatilityModelTwoAsset, N: int = 500,
                 n_subpaths: int = 5000, seed: int = None):
        self.model = model
        self.N = N
        self.n_subpaths = n_subpaths
        self.seed = seed
        self.rng = default_rng(seed)

    def compute_upper_bound(self, coefficients: np.ndarray,
                           use_full_stopping_rule: bool = False,
                           full_coefficients: np.ndarray = None,
                           verbose: bool = False) -> Tuple[float, float]:
        """Compute upper bound using primal-dual method."""
        if use_full_stopping_rule:
            lsmc_full = LSMCFullyObservableTwoAsset(self.model)
            should_stop = lsmc_full.get_stopping_rule(full_coefficients)
        else:
            lsmc = LSMCTwoAsset(self.model)
            should_stop_partial = lsmc.get_stopping_rule(coefficients)
            def should_stop(t, S, X):
                return should_stop_partial(t, S)

        V_samples = np.zeros(self.N)

        for k in range(self.N):
            if verbose and (k + 1) % 100 == 0:
                print(f"  Processing path {k+1}/{self.N}")

            X_path, S_path = self.model.generate_path()

            M_t = 0
            max_value = -np.inf

            for t in range(1, self.model.T + 1):
                delta_t = self._compute_martingale_diff(
                    t, X_path[t-1], S_path[t-1], X_path[t], S_path[t],
                    should_stop, use_full_stopping_rule
                )
                M_t += delta_t

                g_t = self.model.payoff(t, S_path[t])[0]
                max_value = max(max_value, g_t - M_t)

            V_samples[k] = max_value

        return np.mean(V_samples), np.std(V_samples) / np.sqrt(self.N)

    def _compute_martingale_diff(self, t: int, X_prev: np.ndarray, S_prev: np.ndarray,
                                  X_curr: np.ndarray, S_curr: np.ndarray,
                                  should_stop: Callable, use_full_rule: bool) -> float:
        """Compute martingale difference using nested simulation."""
        G_prev = self._estimate_from_state(t, X_prev, S_prev, should_stop,
                                           use_full_rule, from_prev=True)
        G_curr = self._estimate_from_state(t, X_curr, S_curr, should_stop,
                                           use_full_rule, from_prev=False)
        return G_curr - G_prev

    def _estimate_from_state(self, t: int, X: np.ndarray, S: np.ndarray,
                              should_stop: Callable, use_full_rule: bool,
                              from_prev: bool) -> float:
        """Estimate E[g(τ_t) | X, S] using nested simulation."""
        payoffs = np.zeros(self.n_subpaths)

        for j in range(self.n_subpaths):
            x, s = X.copy(), S.copy()

            if from_prev:
                x = self.model.simulate_hidden_state(x, rng=self.rng)
                s = self.model.simulate_observation(x, s, rng=self.rng)
                start_time = t
            else:
                start_time = t

            if use_full_rule:
                stop_now = should_stop(start_time, s.reshape(1, -1), x.reshape(1, -1))[0]
            else:
                stop_now = should_stop(start_time, s.reshape(1, -1), x.reshape(1, -1))[0]

            if stop_now or start_time == self.model.T:
                payoffs[j] = self.model.payoff(start_time, s.reshape(1, -1))[0]
                continue

            for k in range(start_time + 1, self.model.T + 1):
                x = self.model.simulate_hidden_state(x, rng=self.rng)
                s = self.model.simulate_observation(x, s, rng=self.rng)

                if use_full_rule:
                    stop_now = should_stop(k, s.reshape(1, -1), x.reshape(1, -1))[0]
                else:
                    stop_now = should_stop(k, s.reshape(1, -1), x.reshape(1, -1))[0]

                if stop_now or k == self.model.T:
                    payoffs[j] = self.model.payoff(k, s.reshape(1, -1))[0]
                    break

        return np.mean(payoffs)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        # Quick test mode
        run_quick_test()

    elif len(sys.argv) > 1 and sys.argv[1] == "table2":
        # Run only Table II (one asset)
        print("="*70)
        print("Replicating Table II from Ye & Zhou (2012)")
        print("American Put Option on ONE Asset")
        print("Running ALL 10 parameter sets...")
        print("="*70)

        results = run_all_parameter_sets(
            n_paths_lsmc=50000, N=100, m=200, l=10, seed=42,
            output_file="results.txt"
        )

        print("\n" + "="*70)
        print("SUMMARY: Table II (One Asset)")
        print("="*70)
        print(f"{'#':<4} {'Our LB':<10} {'Paper LB':<10} {'Our UB':<10} {'Paper UB':<10}")
        print("-"*50)
        for i in sorted(results.keys()):
            print(f"{i:<4} {results[i]['LB']:<10.4f} {results[i]['Paper_LB']:<10.3f} "
                  f"{results[i]['UB']:<10.4f} {results[i]['Paper_UB']:<10.3f}")

    elif len(sys.argv) > 1 and sys.argv[1] == "table3":
        # Run only Table III (two assets) - APPENDS to results.txt
        print("="*70)
        print("Replicating Table III from Ye & Zhou (2012)")
        print("American Put Option on MINIMUM of TWO Assets")
        print("Running ALL 10 parameter sets...")
        print("="*70)

        results = run_table3_parameter_sets(
            n_paths_lsmc=50000, N=100, m=200, l=10, seed=42,
            output_file="results.txt"
        )

        print("\n" + "="*70)
        print("SUMMARY: Table III (Two Assets)")
        print("="*70)
        print(f"{'#':<4} {'Our LB':<10} {'Paper LB':<10} {'Our UB':<10} {'Paper UB':<10}")
        print("-"*50)
        for i in sorted(results.keys()):
            print(f"{i:<4} {results[i]['LB']:<10.4f} {results[i]['Paper_LB']:<10.3f} "
                  f"{results[i]['UB']:<10.4f} {results[i]['Paper_UB']:<10.3f}")

    elif len(sys.argv) > 1 and sys.argv[1] == "full":
        # Full replication: Table II then Table III
        print("="*70)
        print("FULL REPLICATION of Ye & Zhou (2012)")
        print("Running Table II (one asset) and Table III (two assets)")
        print("="*70)

        print("\n--- Table II: One Asset ---")
        results_t2 = run_all_parameter_sets(
            n_paths_lsmc=50000, N=100, m=200, l=10, seed=42,
            output_file="results.txt"
        )

        print("\n--- Table III: Two Assets ---")
        results_t3 = run_table3_parameter_sets(
            n_paths_lsmc=50000, N=100, m=200, l=10, seed=42,
            output_file="results.txt"
        )

        print("\nAll results saved to 'results.txt'")

    else:
        print("Usage: python optimal_stopping_pomp.py [command]")
        print()
        print("Commands:")
        print("  quick  - Fast test with reduced parameters")
        print("  table2 - Run Table II only (one asset, saves to results.txt)")
        print("  table3 - Run Table III only (two assets, APPENDS to results.txt)")
        print("  full   - Run both Table II and Table III")
        print()
        print("Running quick test by default...")
        run_quick_test()

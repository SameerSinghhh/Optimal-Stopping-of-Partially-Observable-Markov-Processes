"""
Arbitrary Prior via K-Point Approximation: Convergence to Gaussian Ground Truth

Demonstrates that an arbitrary continuous prior can be handled by discretizing it
onto K support points and running the generalized K-point filter.  As K grows,
the K-point posterior mean converges to the exact Gaussian (Kalman-Bucy) solution.

METHOD:
  Given prior theta ~ N(m0, v0):
  1. Discretize onto K quantile-based grid points {theta_1, ..., theta_K} with
     equal weights w_k = 1/K.
  2. Evolve unnormalized log-weights via the combined likelihood:

       d(log w_k) = alpha_k * dX/sigma  -  1/2 * alpha_k^2 * dt  -  Lambda_k * dt
                    ~~~~~~~~~~~~~~~~~~~~    ~~~~~~~~~~~~~~~~~~~~~~    ~~~~~~~~~~~~~~
                    diffusion (Girsanov)    diffusion (Girsanov)     survival

     where alpha_k = theta_k / sigma, Lambda_k = Lambda(X_t, theta_k).

  3. Normalize via log-sum-exp:  pi_k = exp(log_w_k) / sum exp(log_w_j).
  4. Posterior mean:  m_t^K = sum_k pi_k * theta_k.

GROUND TRUTH:
  The exact Gaussian filter (Section 4 of the paper):
    dv_t = -v_t^2 / sigma^2 * dt                          (Riccati, same as Kalman-Bucy)
    dm_t = (v_t / sigma) * dI_t  -  v_t * f(X_t) * dt     (with survival correction)
  where dI_t = (dX_t - m_t dt) / sigma is the innovation.

MAIN RESULT:
  As K -> infinity, the K-point posterior mean converges to the exact Gaussian
  posterior mean, validating the arbitrary-prior approach.
"""

import numpy as np
from numpy.random import default_rng
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})


# =============================================================================
# PARAMETERS (match Gaussian filter defaults)
# =============================================================================

DEFAULT_PARAMS = {
    'm0': 0.2,               # prior mean
    'v0': 0.01,              # prior variance (95% CI ~ [0.0, 0.4])
    'sigma': 0.2,            # diffusion coefficient
    'theta_true': 0.3,       # true drift
    'hazard_coeff': 0.1,     # c in Lambda(X, theta) = c * theta * max(X, 0)^2
    'T': 10.0,               # time horizon
    'dt': 0.01,              # time step
    'X0': 0.5,               # initial condition
    'seed': 2026,            # fixed seed for reproducibility
}


# =============================================================================
# HAZARD RATE (same as bernoulli/gaussian filters)
# =============================================================================

def hazard_rate(X, theta, c=0.1):
    """Lambda(X, theta) = c * theta * max(X, 0)^2."""
    return c * theta * np.maximum(X, 0.0) ** 2


def f_X(X, c=0.1):
    """X-dependent factor: f(X) = c * max(X, 0)^2.  Lambda = f(X) * theta."""
    return c * np.maximum(X, 0.0) ** 2


# =============================================================================
# DISCRETIZE GAUSSIAN PRIOR
# =============================================================================

def discretize_gaussian(m0, v0, K):
    """
    Discretize N(m0, v0) onto K quantile-based grid points.

    Places points at the midpoints of K equal-probability bins:
        theta_k = Phi^{-1}((k - 0.5) / K)  for k = 1, ..., K

    where Phi is the CDF of N(m0, v0).  All weights are 1/K (equal).

    Parameters:
        m0: prior mean
        v0: prior variance
        K:  number of grid points
    Returns:
        thetas: array of K grid points
        weights: array of K weights (all 1/K)
    """
    sigma0 = np.sqrt(v0)
    quantiles = (np.arange(1, K + 1) - 0.5) / K   # (0.5/K, 1.5/K, ..., (K-0.5)/K)
    thetas = norm.ppf(quantiles, loc=m0, scale=sigma0)
    weights = np.ones(K) / K
    return thetas, weights


# =============================================================================
# LOG-SUM-EXP UTILITY
# =============================================================================

def logsumexp(log_w):
    """Numerically stable log-sum-exp."""
    c = np.max(log_w)
    return c + np.log(np.sum(np.exp(log_w - c)))


# =============================================================================
# K-POINT FILTER SIMULATION
# =============================================================================

def simulate_kpoint(K, params=None, rng=None, X_path=None, default_info=None):
    """
    Run the generalized K-point filter on a given (or freshly simulated) path.

    If X_path and default_info are provided, uses that path (for fair comparison
    across different K values).  Otherwise simulates a new path.

    Parameters:
        K:            number of grid points
        params:       parameter dict (defaults to DEFAULT_PARAMS)
        rng:          random number generator (used only if X_path is None)
        X_path:       pre-simulated X trajectory (array of length n_steps+1)
        default_info: tuple (default_time, default_idx) or None

    Returns:
        dict with keys: 't', 'X', 'posterior_mean_with', 'posterior_mean_without',
                        'thetas', 'pi_with', 'pi_without', 'default_time',
                        'default_idx', 'alive', 'params', 'K'
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    m0 = params['m0']
    v0 = params['v0']
    sigma = params['sigma']
    dt = params['dt']
    T = params['T']
    X0 = params['X0']
    c = params['hazard_coeff']
    theta_true = params['theta_true']

    n_steps = int(T / dt)
    t = np.linspace(0, T, n_steps + 1)

    # Discretize the Gaussian prior
    thetas, weights = discretize_gaussian(m0, v0, K)
    alphas = thetas / sigma   # signal-to-noise ratios

    # Simulate or reuse X path
    if X_path is not None:
        X = X_path.copy()
        if default_info is not None:
            default_time, default_idx = default_info
        else:
            default_time, default_idx = None, n_steps
    else:
        if rng is None:
            rng = default_rng(params.get('seed'))
        X = np.zeros(n_steps + 1)
        X[0] = X0
        default_time = None
        default_idx = n_steps
        sqrt_dt = np.sqrt(dt)

        for i in range(n_steps):
            dW = sqrt_dt * rng.standard_normal()
            X[i + 1] = X[i] + theta_true * dt + sigma * dW

            lam_true = hazard_rate(X[i], theta_true, c)
            if rng.random() < lam_true * dt:
                default_time = t[i]
                default_idx = i
                X[i + 1:] = X[i + 1]
                break

    alive = np.ones(n_steps + 1, dtype=bool)
    if default_time is not None:
        alive[default_idx + 1:] = False

    # Initialize log-weights
    log_w_with = np.log(weights).copy()       # with survival
    log_w_without = np.log(weights).copy()    # without survival

    # Storage for posterior means
    m_with = np.zeros(n_steps + 1)
    m_without = np.zeros(n_steps + 1)
    m_with[0] = np.sum(weights * thetas)      # = m0
    m_without[0] = m_with[0]

    # Storage for full posteriors (for optional detailed plots)
    pi_with_hist = np.zeros((n_steps + 1, K))
    pi_without_hist = np.zeros((n_steps + 1, K))
    pi_with_hist[0] = weights.copy()
    pi_without_hist[0] = weights.copy()

    for i in range(n_steps):
        if not alive[i]:
            m_with[i + 1:] = m_with[i]
            m_without[i + 1:] = m_without[i]
            pi_with_hist[i + 1:] = pi_with_hist[i]
            pi_without_hist[i + 1:] = pi_without_hist[i]
            break

        if default_time is not None and i >= default_idx:
            m_with[i + 1:] = m_with[i]
            m_without[i + 1:] = m_without[i]
            pi_with_hist[i + 1:] = pi_with_hist[i]
            pi_without_hist[i + 1:] = pi_without_hist[i]
            break

        # Increment dX
        dX = X[i + 1] - X[i]

        # Update log-weights for each grid point
        # Diffusion term: alpha_k * dX/sigma - 0.5 * alpha_k^2 * dt
        diff_update = alphas * (dX / sigma) - 0.5 * alphas**2 * dt

        # Survival term: -Lambda_k * dt
        lambdas_k = hazard_rate(X[i], thetas, c)   # vectorized over thetas
        surv_update = -lambdas_k * dt

        log_w_with = log_w_with + diff_update + surv_update
        log_w_without = log_w_without + diff_update

        # Normalize via log-sum-exp
        lse_with = logsumexp(log_w_with)
        lse_without = logsumexp(log_w_without)

        pi_with = np.exp(log_w_with - lse_with)
        pi_without = np.exp(log_w_without - lse_without)

        # Posterior means
        m_with[i + 1] = np.sum(pi_with * thetas)
        m_without[i + 1] = np.sum(pi_without * thetas)

        pi_with_hist[i + 1] = pi_with
        pi_without_hist[i + 1] = pi_without

    return {
        't': t,
        'X': X,
        'posterior_mean_with': m_with,
        'posterior_mean_without': m_without,
        'thetas': thetas,
        'pi_with': pi_with_hist,
        'pi_without': pi_without_hist,
        'default_time': default_time,
        'default_idx': default_idx,
        'alive': alive,
        'params': params,
        'K': K,
    }


# =============================================================================
# EXACT GAUSSIAN FILTER (ground truth)
# =============================================================================

def simulate_gaussian_exact(params=None, X_path=None, default_info=None):
    """
    Run the exact Gaussian filter on a given X path (ground truth).

    Uses the Kalman-Bucy update with survival correction:
        dv_t = -v_t^2 / sigma^2 * dt
        dm_t = (v_t / sigma) * dI_t - v_t * f(X_t) * dt

    Parameters:
        params:       parameter dict
        X_path:       pre-simulated X trajectory
        default_info: tuple (default_time, default_idx) or None

    Returns:
        dict with keys: 't', 'm_with', 'm_without', 'v', 'default_time', 'default_idx'
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    m0 = params['m0']
    v0 = params['v0']
    sigma = params['sigma']
    dt = params['dt']
    T = params['T']
    c = params['hazard_coeff']

    n_steps = int(T / dt)
    t = np.linspace(0, T, n_steps + 1)
    X = X_path

    if default_info is not None:
        default_time, default_idx = default_info
    else:
        default_time, default_idx = None, n_steps

    alive = np.ones(n_steps + 1, dtype=bool)
    if default_time is not None:
        alive[default_idx + 1:] = False

    m_with = np.zeros(n_steps + 1)
    m_without = np.zeros(n_steps + 1)
    v = np.zeros(n_steps + 1)

    m_with[0] = m0
    m_without[0] = m0
    v[0] = v0

    for i in range(n_steps):
        if not alive[i] or (default_time is not None and i >= default_idx):
            m_with[i + 1:] = m_with[i]
            m_without[i + 1:] = m_without[i]
            v[i + 1:] = v[i]
            break

        dX = X[i + 1] - X[i]

        # Variance update (Riccati)
        v[i + 1] = v[i] - (v[i]**2 / sigma**2) * dt

        # Innovations
        dI_with = (dX - m_with[i] * dt) / sigma
        dI_without = (dX - m_without[i] * dt) / sigma

        # Mean updates
        fX = f_X(X[i], c)
        m_with[i + 1] = m_with[i] + (v[i] / sigma) * dI_with - v[i] * fX * dt
        m_without[i + 1] = m_without[i] + (v[i] / sigma) * dI_without

    return {
        't': t,
        'm_with': m_with,
        'm_without': m_without,
        'v': v,
        'default_time': default_time,
        'default_idx': default_idx,
    }


# =============================================================================
# SIMULATE SHARED PATH
# =============================================================================

def simulate_X_path(params=None, rng=None):
    """
    Simulate a single X path and default time, shared across all filters.

    Returns:
        X:            array of length n_steps+1
        t:            time grid
        default_time: float or None
        default_idx:  int
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()
    if rng is None:
        rng = default_rng(params.get('seed'))

    sigma = params['sigma']
    dt = params['dt']
    T = params['T']
    X0 = params['X0']
    c = params['hazard_coeff']
    theta_true = params['theta_true']

    n_steps = int(T / dt)
    sqrt_dt = np.sqrt(dt)
    t = np.linspace(0, T, n_steps + 1)

    X = np.zeros(n_steps + 1)
    X[0] = X0
    default_time = None
    default_idx = n_steps

    for i in range(n_steps):
        dW = sqrt_dt * rng.standard_normal()
        X[i + 1] = X[i] + theta_true * dt + sigma * dW

        lam_true = hazard_rate(X[i], theta_true, c)
        if rng.random() < lam_true * dt:
            default_time = t[i]
            default_idx = i
            X[i + 1:] = X[i + 1]
            break

    return X, t, default_time, default_idx


# =============================================================================
# CONVERGENCE EXPERIMENT
# =============================================================================

def run_convergence(K_values=None, params=None, seed=2026):
    """
    Run K-point filters for multiple K values and the exact Gaussian filter
    on the SAME path, then compute errors.

    Returns:
        results: dict with K_values, kpoint_results, gaussian_result, errors
    """
    if K_values is None:
        K_values = [3, 5, 10, 25, 50, 100]
    if params is None:
        params = DEFAULT_PARAMS.copy()

    # Simulate shared path
    rng = default_rng(seed)
    X, t, default_time, default_idx = simulate_X_path(params, rng)
    default_info = (default_time, default_idx) if default_time is not None else None

    # Exact Gaussian filter (ground truth)
    gauss = simulate_gaussian_exact(params, X_path=X, default_info=default_info)

    # K-point filters
    kpoint_results = {}
    errors = {}
    alive_mask = np.ones(len(t), dtype=bool)
    if default_time is not None:
        alive_mask[default_idx + 1:] = False

    for K in K_values:
        res = simulate_kpoint(K, params, X_path=X, default_info=default_info)
        kpoint_results[K] = res

        # Compute errors (only over alive region)
        diff = np.abs(res['posterior_mean_with'][alive_mask] -
                      gauss['m_with'][alive_mask])
        errors[K] = {
            'max_error': np.max(diff),
            'mean_error': np.mean(diff),
            'final_error': np.abs(res['posterior_mean_with'][default_idx] -
                                  gauss['m_with'][default_idx]),
        }

    return {
        'K_values': K_values,
        'kpoint_results': kpoint_results,
        'gaussian': gauss,
        'X': X,
        't': t,
        'default_time': default_time,
        'default_idx': default_idx,
        'errors': errors,
        'alive_mask': alive_mask,
        'params': params,
    }


# =============================================================================
# MULTI-PATH CONVERGENCE (for robustness)
# =============================================================================

def run_multi_path_convergence(K_values=None, params=None, n_paths=20, base_seed=42):
    """
    Run convergence experiment across multiple independent paths and average errors.

    Returns:
        K_values, avg_max_errors, avg_mean_errors (arrays)
    """
    if K_values is None:
        K_values = [3, 5, 10, 25, 50, 100]
    if params is None:
        params = DEFAULT_PARAMS.copy()

    master_rng = default_rng(base_seed)
    max_errors = {K: [] for K in K_values}
    mean_errors = {K: [] for K in K_values}

    for _ in range(n_paths):
        seed = master_rng.integers(0, 2**31)
        result = run_convergence(K_values, params, seed=seed)
        for K in K_values:
            max_errors[K].append(result['errors'][K]['max_error'])
            mean_errors[K].append(result['errors'][K]['mean_error'])

    avg_max = np.array([np.mean(max_errors[K]) for K in K_values])
    avg_mean = np.array([np.mean(mean_errors[K]) for K in K_values])

    return K_values, avg_max, avg_mean


# =============================================================================
# PLOTTING
# =============================================================================

def plot_convergence(result, save_path='figures/figure6_arbitrary_prior_convergence.png'):
    """
    Main figure: K-point posterior means converging to exact Gaussian.

    Layout: 2x2
      (0,0) Observed process X_t
      (0,1) Posterior means: K-point for several K + exact Gaussian
      (1,0) Error |m_K - m_Gaussian| over time for each K
      (1,1) Max error vs K (convergence rate)
    """
    t = result['t']
    X = result['X']
    gauss = result['gaussian']
    params = result['params']
    default_time = result['default_time']
    default_idx = result['default_idx']
    alive = result['alive_mask']

    # Plot up to default or end
    if default_time is not None:
        plot_end = min(default_idx + int(0.5 / params['dt']), len(t) - 1)
    else:
        plot_end = len(t) - 1
    t_plot = t[:plot_end + 1]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        'Arbitrary Prior: K-Point Approximation Converging to Exact Gaussian\n'
        f'(Prior: N({params["m0"]}, {params["v0"]}), '
        f'sigma={params["sigma"]}, theta_true={params["theta_true"]})',
        fontsize=14, fontweight='bold'
    )

    # Color scheme for K values
    K_values = result['K_values']
    cmap = plt.cm.viridis
    colors = {K: cmap(i / (len(K_values) - 1)) for i, K in enumerate(K_values)}

    # --- (0,0) Observed Process ---
    ax = axes[0, 0]
    ax.plot(t_plot, X[:plot_end + 1], color='steelblue', linewidth=0.8)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.5,
                   label=f'Default at t={default_time:.2f}')
        ax.legend(loc='upper left')
    ax.set_xlabel('Time t')
    ax.set_ylabel('X_t')
    ax.set_title(f'Observed Process (theta_true = {params["theta_true"]})')
    ax.grid(True, alpha=0.3)

    # --- (0,1) Posterior Means ---
    ax = axes[0, 1]
    for K in K_values:
        res_k = result['kpoint_results'][K]
        ax.plot(t_plot, res_k['posterior_mean_with'][:plot_end + 1],
                color=colors[K], linewidth=0.9, alpha=0.8, label=f'K={K}')

    ax.plot(t_plot, gauss['m_with'][:plot_end + 1],
            color='red', linewidth=2.0, linestyle='--', label='Exact Gaussian')
    ax.axhline(params['theta_true'], color='darkgreen', linestyle=':',
               linewidth=1.0, alpha=0.6, label=f'theta_true={params["theta_true"]}')
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=0.8, alpha=0.3)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior mean m_t')
    ax.set_title('K-Point Posterior Mean vs Exact Gaussian')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- (1,0) Error over time ---
    ax = axes[1, 0]
    for K in K_values:
        res_k = result['kpoint_results'][K]
        error_t = np.abs(res_k['posterior_mean_with'][:plot_end + 1] -
                         gauss['m_with'][:plot_end + 1])
        ax.plot(t_plot, error_t, color=colors[K], linewidth=0.8, alpha=0.8,
                label=f'K={K}')
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=0.8, alpha=0.3)
    ax.set_xlabel('Time t')
    ax.set_ylabel('|m_K - m_Gaussian|')
    ax.set_title('Approximation Error Over Time')
    ax.legend(loc='best', fontsize=8)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # --- (1,1) Max Error vs K ---
    ax = axes[1, 1]
    max_errors = [result['errors'][K]['max_error'] for K in K_values]
    mean_errors = [result['errors'][K]['mean_error'] for K in K_values]

    ax.plot(K_values, max_errors, 'o-', color='firebrick', linewidth=1.5,
            markersize=6, label='Max |m_K - m_Gaussian|')
    ax.plot(K_values, mean_errors, 's--', color='darkorange', linewidth=1.5,
            markersize=5, label='Mean |m_K - m_Gaussian|')
    ax.set_xlabel('Number of grid points K')
    ax.set_ylabel('Error')
    ax.set_title('Convergence: Error vs K')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Convergence figure saved to: {save_path}")


def plot_multi_path_convergence(K_values, avg_max, avg_mean,
                                save_path='figures/figure7_convergence_rate.png'):
    """
    Figure 7: Averaged convergence rate across multiple paths.
    Single plot: log-log of error vs K, with reference slope.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
    fig.suptitle(
        'K-Point Approximation: Convergence Rate (Averaged Over 20 Paths)',
        fontsize=13, fontweight='bold'
    )

    K_arr = np.array(K_values, dtype=float)

    ax.plot(K_arr, avg_max, 'o-', color='firebrick', linewidth=1.5,
            markersize=7, label='Avg max error')
    ax.plot(K_arr, avg_mean, 's--', color='darkorange', linewidth=1.5,
            markersize=6, label='Avg mean error')

    # Reference slope: O(1/K) and O(1/K^2)
    ref_K = np.linspace(K_arr[0], K_arr[-1], 100)
    scale1 = avg_max[0] * K_arr[0]
    scale2 = avg_max[0] * K_arr[0]**2
    ax.plot(ref_K, scale1 / ref_K, ':', color='gray', linewidth=1.0,
            label='O(1/K) reference')
    ax.plot(ref_K, scale2 / ref_K**2, ':', color='silver', linewidth=1.0,
            label='O(1/K²) reference')

    ax.set_xlabel('Number of grid points K')
    ax.set_ylabel('Error |m_K - m_Gaussian|')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Multi-path convergence figure saved to: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 65)
    print("ARBITRARY PRIOR: K-POINT APPROXIMATION CONVERGENCE TEST")
    print("=" * 65)
    print()

    params = DEFAULT_PARAMS.copy()

    print("Parameters:")
    print(f"  Prior:       theta ~ N({params['m0']}, {params['v0']})")
    print(f"  sigma      = {params['sigma']}")
    print(f"  theta_true = {params['theta_true']}")
    print(f"  Lambda(X,theta) = {params['hazard_coeff']} * theta * max(X,0)^2")
    print(f"  T = {params['T']},  dt = {params['dt']},  X_0 = {params['X0']}")
    print()

    # --- Single path convergence ---
    K_values = [3, 5, 10, 25, 50, 100]
    print(f"Running K-point filters for K = {K_values} on a single path...")
    result = run_convergence(K_values, params, seed=2026)

    if result['default_time'] is not None:
        print(f"  Path defaulted at t = {result['default_time']:.3f}")
    else:
        print(f"  Path survived to T = {params['T']}")

    print()
    print("Single-path convergence results:")
    print(f"  {'K':>5}  {'Max Error':>12}  {'Mean Error':>12}  {'Final Error':>12}")
    print(f"  {'-'*5}  {'-'*12}  {'-'*12}  {'-'*12}")
    for K in K_values:
        e = result['errors'][K]
        print(f"  {K:5d}  {e['max_error']:12.6f}  {e['mean_error']:12.6f}  "
              f"{e['final_error']:12.6f}")
    print()

    # --- Validation checks ---
    print("Validation:")

    # Check 1: All posteriors sum to 1
    for K in K_values:
        res_k = result['kpoint_results'][K]
        alive_idx = np.where(result['alive_mask'])[0]
        pi_sums = np.sum(res_k['pi_with'][alive_idx], axis=1)
        max_deviation = np.max(np.abs(pi_sums - 1.0))
        status = "PASS" if max_deviation < 1e-10 else "CHECK"
        if K == K_values[0] or K == K_values[-1]:
            print(f"  K={K:3d}: pi sums to 1?  {status} "
                  f"(max deviation: {max_deviation:.2e})")

    # Check 2: Posterior mean converges toward theta_true
    theta_true = params['theta_true']
    final = result['default_idx']
    gauss_final = result['gaussian']['m_with'][final]
    print(f"  Exact Gaussian final m = {gauss_final:.4f} "
          f"(theta_true = {theta_true})")
    for K in [K_values[0], K_values[-1]]:
        res_k = result['kpoint_results'][K]
        kfinal = res_k['posterior_mean_with'][final]
        print(f"  K={K:3d} final m = {kfinal:.4f} "
              f"(error vs Gaussian: {abs(kfinal - gauss_final):.6f})")

    # Check 3: Convergence is monotone (errors decrease with K)
    max_errs = [result['errors'][K]['max_error'] for K in K_values]
    is_monotone = all(max_errs[i] >= max_errs[i + 1] for i in range(len(max_errs) - 1))
    print(f"  Error monotonically decreasing in K? "
          f"{'PASS' if is_monotone else 'CHECK (non-monotone, expected for single path)'}")
    print()

    # --- Generate single-path figure ---
    print("Generating Figure 6 (single path convergence)...")
    plot_convergence(result)
    print()

    # --- Multi-path averaged convergence ---
    print("Running multi-path convergence (20 paths)...")
    K_multi = [3, 5, 10, 25, 50, 100]
    K_arr, avg_max, avg_mean = run_multi_path_convergence(
        K_multi, params, n_paths=20, base_seed=42)

    print()
    print("Multi-path averaged convergence:")
    print(f"  {'K':>5}  {'Avg Max Error':>14}  {'Avg Mean Error':>14}")
    print(f"  {'-'*5}  {'-'*14}  {'-'*14}")
    for i, K in enumerate(K_arr):
        print(f"  {K:5d}  {avg_max[i]:14.6f}  {avg_mean[i]:14.6f}")
    print()

    print("Generating Figure 7 (multi-path convergence rate)...")
    plot_multi_path_convergence(K_arr, avg_max, avg_mean)
    print()

    # --- Sanity check: K=2 should behave like Bernoulli ---
    print("Sanity check: K=2 should approximate Bernoulli filter")
    res_k2 = run_convergence([2], params, seed=2026)
    k2 = res_k2['kpoint_results'][2]
    print(f"  K=2 grid points: {k2['thetas']}")
    print(f"  (Compare to Bernoulli theta_1={0.1}, theta_2={0.3})")
    print(f"  K=2 final posterior mean: {k2['posterior_mean_with'][res_k2['default_idx']]:.4f}")
    print(f"  Exact Gaussian final:     {res_k2['gaussian']['m_with'][res_k2['default_idx']]:.4f}")
    print()

    print("Done.")


if __name__ == '__main__':
    main()

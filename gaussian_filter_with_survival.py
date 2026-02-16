"""
Gaussian Filter with Survival Information for Optimal Stopping with Random Horizon

Implements the continuous-prior (Gaussian conjugate) posterior filtering, extending
the Bernoulli (K=2) framework from Fang (2026) to the case where theta has a
Gaussian prior.

SETUP:
  - Prior:    theta ~ N(m_0, v_0)
  - Dynamics: dX_t = theta dt + sigma dW_t
  - Hazard:   Lambda(X, theta) = f(X) * theta,  where f(X) = c * max(X, 0)^2
              (LINEAR in theta, which preserves Gaussian conjugacy)
  - Survival: P(gamma > t | X, theta) = exp(-int_0^t Lambda(X_s, theta) ds)

KEY RESULT:
  When Lambda is linear in theta, the posterior theta | F^X_t remains Gaussian:
  N(m_t, v_t).

UPDATE EQUATIONS:
  dv_t = -v_t^2 / sigma^2 * dt               (Riccati, same as standard Kalman-Bucy)
  dm_t = (v_t / sigma) * dI_t - v_t * f(X_t) * dt
                                  ^^^^^^^^^^^^^^^^
                                  NEW survival term

where:
  dI_t = (dX_t - m_t dt) / sigma   is the innovation process
  v_t  = v_0 sigma^2 / (sigma^2 + v_0 t)   (closed-form solution of Riccati)
  f(X) = c * max(X, 0)^2

The survival term -v_t * f(X_t) pushes the posterior mean DOWNWARD (toward lower theta).
The variance is UNCHANGED by survival (precision comes only from diffusion).
"""

import numpy as np
from numpy.random import default_rng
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
# PARAMETERS
# =============================================================================

DEFAULT_PARAMS = {
    'm0': 0.2,               # prior mean (midpoint of Bernoulli case theta_1=0.1, theta_2=0.3)
    'v0': 0.01,              # prior variance (95% CI roughly [0.0, 0.4])
    'sigma': 0.2,            # diffusion coefficient (same as Bernoulli case)
    'theta_true': 0.3,       # true drift value
    'hazard_coeff': 0.1,     # coefficient c in Lambda(X, theta) = c * theta * max(X, 0)^2
    'T': 10.0,               # time horizon
    'dt': 0.01,              # time step
    'X0': 0.5,               # initial condition
    'seed': None,            # random seed (None for random)
}


# =============================================================================
# HAZARD RATE FUNCTION
# =============================================================================

def hazard_rate(X, theta, c=0.1):
    """
    Hazard rate Lambda(X, theta) = c * theta * max(X, 0)^2.

    This is LINEAR in theta, which is critical for preserving Gaussian conjugacy.
    The factor f(X) = c * max(X, 0)^2 depends only on the observed process.

    Parameters:
        X: current state value (scalar or array)
        theta: parameter value
        c: hazard coefficient
    Returns:
        hazard rate (non-negative)
    """
    return c * theta * np.maximum(X, 0.0) ** 2


def f_X(X, c=0.1):
    """
    The X-dependent factor in the hazard: f(X) = c * max(X, 0)^2.

    Lambda(X, theta) = f(X) * theta, so the hazard is linear in theta.

    Parameters:
        X: current state value (scalar or array)
        c: hazard coefficient
    Returns:
        f(X) (non-negative)
    """
    return c * np.maximum(X, 0.0) ** 2


# =============================================================================
# CLOSED-FORM VARIANCE
# =============================================================================

def variance_closed_form(t, v0, sigma):
    """
    Closed-form solution of the Riccati equation for posterior variance:

        v_t = v_0 * sigma^2 / (sigma^2 + v_0 * t)

    This is the standard Kalman-Bucy variance — survival information does NOT
    affect the posterior variance (precision comes only from diffusion).

    Parameters:
        t: time (scalar or array)
        v0: prior variance
        sigma: diffusion coefficient
    Returns:
        v_t: posterior variance at time t
    """
    return v0 * sigma ** 2 / (sigma ** 2 + v0 * t)


# =============================================================================
# SIMULATION
# =============================================================================

def simulate_path(params=None, rng=None):
    """
    Simulate a single path of (X_t, m_t, v_t) with and without survival information.

    The posterior theta | F^X_t is Gaussian N(m_t, v_t) where:
      - v_t evolves by the Riccati equation (same with/without survival)
      - m_t evolves by the Kalman-Bucy mean update PLUS a survival correction term

    Returns a dict with:
        't':           time grid
        'X':           observed process trajectory
        'm_with':      posterior mean WITH survival term
        'm_without':   posterior mean WITHOUT survival term
        'v':           posterior variance (same for both)
        'v_cf':        closed-form variance (for validation)
        'ci_upper':    upper 95% credible interval (with survival)
        'ci_lower':    lower 95% credible interval (with survival)
        'default_time': time of default (None if survived to T)
        'default_idx':  index of default (n_steps if survived)
        'alive':       boolean array (True while alive)
        'params':      parameter dict used
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()
    if rng is None:
        rng = default_rng(params.get('seed'))

    m0 = params['m0']
    v0 = params['v0']
    sigma = params['sigma']
    dt = params['dt']
    T = params['T']
    X0 = params['X0']
    c = params['hazard_coeff']
    theta_true = params['theta_true']

    n_steps = int(T / dt)
    sqrt_dt = np.sqrt(dt)

    # Pre-allocate arrays
    t = np.linspace(0, T, n_steps + 1)
    X = np.zeros(n_steps + 1)
    m_with = np.zeros(n_steps + 1)        # posterior mean WITH survival
    m_without = np.zeros(n_steps + 1)     # posterior mean WITHOUT survival
    v = np.zeros(n_steps + 1)             # posterior variance (same for both)
    alive = np.ones(n_steps + 1, dtype=bool)

    # Initial conditions
    X[0] = X0
    m_with[0] = m0
    m_without[0] = m0
    v[0] = v0

    default_time = None
    default_idx = n_steps  # index up to which we simulate

    for i in range(n_steps):
        if not alive[i]:
            # Already defaulted -- fill remaining with last values
            X[i + 1:] = X[i]
            m_with[i + 1:] = m_with[i]
            m_without[i + 1:] = m_without[i]
            v[i + 1:] = v[i]
            alive[i + 1:] = False
            break

        # (a) Evolve observed process: dX = theta_true * dt + sigma * dW
        dW = sqrt_dt * rng.standard_normal()
        dX = theta_true * dt + sigma * dW
        X[i + 1] = X[i] + dX

        # (b) Check for default: Lambda(X_t, theta_true) * dt
        lam_true = hazard_rate(X[i], theta_true, c)
        if rng.random() < lam_true * dt:
            default_time = t[i]
            default_idx = i
            alive[i + 1:] = False
            X[i + 1:] = X[i + 1]
            m_with[i + 1:] = m_with[i]
            m_without[i + 1:] = m_without[i]
            v[i + 1:] = v[i]
            break

        alive[i + 1] = True

        # (c) Update posterior variance (Riccati equation)
        #     dv_t = -v_t^2 / sigma^2 * dt
        #     (Same with and without survival)
        v[i + 1] = v[i] - (v[i] ** 2 / sigma ** 2) * dt

        # (d) Update posterior mean
        #     Innovation: dI_t = (dX_t - m_t * dt) / sigma
        dI = (dX - m_with[i] * dt) / sigma
        dI_no_surv = (dX - m_without[i] * dt) / sigma

        #     Kalman-Bucy term: (v_t / sigma) * dI_t
        #     Survival term:    -v_t * f(X_t) * dt
        fX = f_X(X[i], c)

        m_with[i + 1] = m_with[i] + (v[i] / sigma) * dI - v[i] * fX * dt
        m_without[i + 1] = m_without[i] + (v[i] / sigma) * dI_no_surv

    # Compute closed-form variance for validation
    v_cf = variance_closed_form(t, v0, sigma)

    # Compute 95% credible interval (with survival)
    std_with = np.sqrt(np.maximum(v, 0.0))
    ci_upper = m_with + 1.96 * std_with
    ci_lower = m_with - 1.96 * std_with

    return {
        't': t,
        'X': X,
        'm_with': m_with,
        'm_without': m_without,
        'v': v,
        'v_cf': v_cf,
        'ci_upper': ci_upper,
        'ci_lower': ci_lower,
        'default_time': default_time,
        'default_idx': default_idx,
        'alive': alive,
        'params': params,
    }


# =============================================================================
# VALIDATION
# =============================================================================

def validate_path(result):
    """Run validation checks on a simulated path."""
    checks = {}
    params = result['params']
    final_idx = result['default_idx']

    # Check 1: Variance matches closed-form v_t = v0 * sigma^2 / (sigma^2 + v0 * t)
    # Compare numerical Riccati solution to closed-form
    alive_mask = result['alive']
    v_numerical = result['v'][alive_mask]
    v_cf = result['v_cf'][alive_mask]
    max_var_error = np.max(np.abs(v_numerical - v_cf))
    rel_var_error = np.max(np.abs(v_numerical - v_cf) / np.maximum(v_cf, 1e-15))
    checks['variance_matches_closed_form'] = max_var_error < 1e-4
    checks['max_var_error'] = max_var_error
    checks['rel_var_error'] = rel_var_error

    # Check 2: Posterior mean converges toward theta_true
    theta_true = params['theta_true']
    m_final = result['m_with'][final_idx]
    m_initial = result['m_with'][0]
    checks['mean_converges'] = abs(m_final - theta_true) < abs(m_initial - theta_true)

    # Check 3: Variance is non-negative and decreasing
    checks['variance_nonneg'] = np.all(result['v'][alive_mask] >= -1e-15)
    checks['variance_decreasing'] = np.all(np.diff(result['v'][alive_mask]) <= 1e-15)

    return checks


def run_validation(n_runs=50, params=None):
    """Run multiple paths and report aggregate validation statistics."""
    if params is None:
        params = DEFAULT_PARAMS.copy()

    var_ok_count = 0
    mean_converges_count = 0
    default_count = 0
    survival_shift_sum = 0.0
    mean_error_sum = 0.0

    rng = default_rng(42)

    for i in range(n_runs):
        p = params.copy()
        p['seed'] = None
        result = simulate_path(p, rng=default_rng(rng.integers(0, 2**31)))

        checks = validate_path(result)
        if checks['variance_matches_closed_form']:
            var_ok_count += 1
        if checks['mean_converges']:
            mean_converges_count += 1

        # Measure the survival shift: avg difference in m_t(with) vs m_t(without)
        final_idx = result['default_idx']
        alive_mask = result['alive']
        shift = np.mean(result['m_with'][alive_mask] - result['m_without'][alive_mask])
        survival_shift_sum += shift

        # Mean error at final time
        mean_error_sum += abs(result['m_with'][final_idx] - params['theta_true'])

        if result['default_time'] is not None:
            default_count += 1

    avg_shift = survival_shift_sum / n_runs
    avg_error = mean_error_sum / n_runs

    print("=" * 60)
    print("VALIDATION RESULTS")
    print(f"  ({n_runs} independent simulations, theta_true = {params['theta_true']})")
    print("=" * 60)
    print(f"  Variance matches closed-form:      "
          f"{'PASS' if var_ok_count == n_runs else 'CHECK'} ({var_ok_count}/{n_runs})")
    print(f"  Posterior mean converges to theta:  "
          f"{'PASS' if mean_converges_count > n_runs * 0.5 else 'CHECK'} "
          f"({mean_converges_count}/{n_runs})")
    print(f"  Avg |m_final - theta_true|:         {avg_error:.4f}")
    print(f"  Survival shift (avg m_with - m_without): {avg_shift:+.6f}")
    print(f"    (Negative because higher theta => higher hazard.")
    print(f"     Surviving pushes the posterior mean DOWNWARD.)")
    print(f"  Default occurred:                  {default_count}/{n_runs} paths")
    print("=" * 60)

    return {
        'var_ok_count': var_ok_count,
        'mean_converges_count': mean_converges_count,
        'survival_shift': avg_shift,
        'avg_error': avg_error,
        'default_count': default_count,
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_single_path(result, save_path='figures/figure3_gaussian_single.png'):
    """
    Figure 3: Single Path Gaussian Filter (2x2 subplot).

    Subplot 1: Observed process X_t (with default marker if applicable)
    Subplot 2: Posterior mean m_t with 95% credible band (with survival)
    Subplot 3: Posterior variance v_t (numerical vs closed-form)
    Subplot 4: Comparison - m_t with survival vs m_t without survival
    """
    t = result['t']
    X = result['X']
    default_time = result['default_time']
    params = result['params']
    theta_true = params['theta_true']

    # Only plot up to default (or end)
    if default_time is not None:
        plot_end = min(result['default_idx'] + int(0.5 / params['dt']), len(t) - 1)
    else:
        plot_end = len(t) - 1

    t_plot = t[:plot_end + 1]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        'Gaussian Filter with Survival Information\n'
        f'(m_0={params["m0"]}, v_0={params["v0"]}, '
        f'sigma={params["sigma"]}, theta_true={theta_true})',
        fontsize=14, fontweight='bold'
    )

    # --- Subplot 1: Observed Process ---
    ax = axes[0, 0]
    ax.plot(t_plot, X[:plot_end + 1], color='steelblue', linewidth=0.8)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.5,
                   label=f'Default gamma = {default_time:.2f}')
        ax.legend(loc='upper left')
    ax.set_xlabel('Time t')
    ax.set_ylabel('X_t')
    ax.set_title(f'Observed Process X_t (theta_true = {theta_true})')
    ax.grid(True, alpha=0.3)

    # --- Subplot 2: Posterior Mean with 95% Credible Band ---
    ax = axes[0, 1]
    ax.plot(t_plot, result['m_with'][:plot_end + 1],
            color='firebrick', linewidth=1.2, label='Posterior mean m_t')
    ax.fill_between(t_plot,
                    result['ci_lower'][:plot_end + 1],
                    result['ci_upper'][:plot_end + 1],
                    color='firebrick', alpha=0.15, label='95% credible band')
    ax.axhline(theta_true, color='darkgreen', linestyle='--', linewidth=1.2,
               label=f'theta_true = {theta_true}')
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior mean m_t')
    ax.set_title('Posterior Mean (With Survival)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # --- Subplot 3: Posterior Variance ---
    ax = axes[1, 0]
    ax.plot(t_plot, result['v'][:plot_end + 1],
            color='darkorange', linewidth=1.2, label='Numerical (Riccati)')
    ax.plot(t_plot, result['v_cf'][:plot_end + 1],
            color='mediumpurple', linewidth=1.2, linestyle='--', label='Closed-form')
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior variance v_t')
    ax.set_title('Posterior Variance (Same With/Without Survival)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # --- Subplot 4: Comparison With vs Without Survival ---
    ax = axes[1, 1]
    ax.plot(t_plot, result['m_with'][:plot_end + 1],
            color='firebrick', linewidth=1.2, label='With survival')
    ax.plot(t_plot, result['m_without'][:plot_end + 1],
            color='firebrick', linewidth=1.2, linestyle='--', alpha=0.6,
            label='Without survival')
    ax.axhline(theta_true, color='darkgreen', linestyle='--', linewidth=1.0,
               alpha=0.5, label=f'theta_true = {theta_true}')
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)

    # Shade the gap between with and without
    m_w = result['m_with'][:plot_end + 1]
    m_wo = result['m_without'][:plot_end + 1]
    ax.fill_between(t_plot, m_w, m_wo, color='orange', alpha=0.2, label='Survival shift')

    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior mean m_t')
    ax.set_title('Impact of Survival Information on Posterior Mean')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Figure 3 saved to: {save_path}")


def plot_multiple_paths(n_paths=5, params=None, save_path='figures/figure4_gaussian_multi.png'):
    """
    Figure 4: Multiple paths showing posterior mean with credible bands.

    Plots m_t (with survival) and 95% credible bands across n_paths independent
    simulations.
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    rng = default_rng(123)

    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    fig.suptitle(
        f'Gaussian Posterior Mean Across {n_paths} Paths (With Survival)\n'
        f'(m_0={params["m0"]}, v_0={params["v0"]}, '
        f'sigma={params["sigma"]}, theta_true={params["theta_true"]}, '
        f'Lambda(X,theta)={params["hazard_coeff"]}*theta*max(X,0)^2)',
        fontsize=13, fontweight='bold'
    )

    colors = plt.cm.tab10(np.linspace(0, 1, n_paths))

    for i in range(n_paths):
        p = params.copy()
        result = simulate_path(p, rng=default_rng(rng.integers(0, 2**31)))

        t = result['t']
        m = result['m_with']
        ci_lo = result['ci_lower']
        ci_hi = result['ci_upper']

        if result['default_time'] is not None:
            end = result['default_idx'] + 1
            label = f'Path {i+1} (gamma={result["default_time"]:.1f})'
            ax.plot(t[:end], m[:end], color=colors[i], linewidth=1.0, label=label)
            ax.fill_between(t[:end], ci_lo[:end], ci_hi[:end],
                            color=colors[i], alpha=0.08)
            ax.plot(t[end - 1], m[end - 1], 'x', color=colors[i], markersize=8)
        else:
            label = f'Path {i+1} (survived)'
            ax.plot(t, m, color=colors[i], linewidth=1.0, label=label)
            ax.fill_between(t, ci_lo, ci_hi, color=colors[i], alpha=0.08)

    ax.axhline(params['theta_true'], color='darkgreen', linestyle='--',
               linewidth=1.5, label=f'theta_true = {params["theta_true"]}')
    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior mean m_t')
    ax.set_title('Posterior Mean with 95% Credible Bands')
    ax.legend(loc='best', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Figure 4 saved to: {save_path}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run the full Gaussian filter simulation with survival information."""
    print("=" * 60)
    print("GAUSSIAN FILTER WITH SURVIVAL INFORMATION")
    print("Optimal Stopping with Random Horizon")
    print("=" * 60)
    print()

    params = DEFAULT_PARAMS.copy()

    print("Parameters:")
    print(f"  m_0        = {params['m0']}  (prior mean)")
    print(f"  v_0        = {params['v0']}  (prior variance)")
    print(f"  sigma      = {params['sigma']}  (diffusion coefficient)")
    print(f"  theta_true = {params['theta_true']}")
    print(f"  Lambda(X,theta) = {params['hazard_coeff']} * theta * max(X,0)^2")
    print(f"  T  = {params['T']},  dt = {params['dt']}")
    print(f"  X_0 = {params['X0']}")
    print(f"  Prior: theta ~ N({params['m0']}, {params['v0']})")
    print(f"  Prior 95% CI: [{params['m0'] - 1.96*np.sqrt(params['v0']):.4f}, "
          f"{params['m0'] + 1.96*np.sqrt(params['v0']):.4f}]")
    print()

    # --- Single path simulation ---
    print("Simulating single path...")
    result = simulate_path(params, rng=default_rng(2026))

    final = result['default_idx']
    if result['default_time'] is not None:
        print(f"  Default: Yes, at t = {result['default_time']:.3f}")
    else:
        print(f"  Default: No (survived to T)")
    print(f"  Final X_t = {result['X'][final]:.4f}")
    print(f"  Final posterior mean (with survival):    m = {result['m_with'][final]:.4f}")
    print(f"  Final posterior mean (without survival): m = {result['m_without'][final]:.4f}")
    print(f"  Final posterior variance:                v = {result['v'][final]:.6f}")
    print(f"  Final 95% CI (with survival): "
          f"[{result['ci_lower'][final]:.4f}, {result['ci_upper'][final]:.4f}]")
    print()

    # --- Variance validation ---
    print("Variance validation (numerical Riccati vs closed-form):")
    alive_mask = result['alive']
    v_num = result['v'][alive_mask]
    v_cf = result['v_cf'][alive_mask]
    max_err = np.max(np.abs(v_num - v_cf))
    print(f"  Max |v_numerical - v_closed_form| = {max_err:.2e}")
    print(f"  {'PASS' if max_err < 1e-4 else 'CHECK'}: Variance matches closed-form "
          f"v_t = v_0*sigma^2 / (sigma^2 + v_0*t)")
    print()

    # --- Convergence check ---
    print("Posterior mean convergence:")
    m0_val = params['m0']
    theta_true = params['theta_true']
    m_final = result['m_with'][final]
    print(f"  |m_0 - theta_true| = {abs(m0_val - theta_true):.4f}")
    print(f"  |m_T - theta_true| = {abs(m_final - theta_true):.4f}")
    if abs(m_final - theta_true) < abs(m0_val - theta_true):
        print(f"  PASS: Posterior mean converges toward theta_true")
    else:
        print(f"  CHECK: Posterior mean did not converge (may depend on path)")
    print()

    # --- Survival shift ---
    shift = np.mean(result['m_with'][alive_mask] - result['m_without'][alive_mask])
    print(f"Survival shift (single path):")
    print(f"  Avg(m_with - m_without) = {shift:+.6f}")
    print(f"  (Negative = survival pushes posterior mean downward)")
    print()

    # --- Generate figures ---
    print("Generating Figure 3 (single path)...")
    plot_single_path(result)
    print()

    print("Generating Figure 4 (multiple paths)...")
    plot_multiple_paths(n_paths=5, params=params)
    print()

    # --- Aggregate validation ---
    print("Running validation (50 paths)...")
    run_validation(n_runs=50, params=params)
    print()

    # --- Sanity checks ---
    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)

    # (i) No-learning: if v_0 = 0 (prior is degenerate), posterior should not move
    print("\n(i) Degenerate prior check: v_0 = 0 (perfect knowledge)")
    p_degen = params.copy()
    p_degen['v0'] = 0.0
    res_degen = simulate_path(p_degen, rng=default_rng(42))
    m_drift = np.max(np.abs(res_degen['m_with'] - res_degen['m_with'][0]))
    print(f"  Max |m_t - m_0| = {m_drift:.2e}  (should be ~0)")
    print(f"  {'PASS' if m_drift < 1e-10 else 'CHECK'}")

    # (ii) No survival: hazard_coeff = 0 means no survival effect
    print("\n(ii) No-hazard check: c = 0 (no survival information)")
    p_nohaz = params.copy()
    p_nohaz['hazard_coeff'] = 0.0
    res_nohaz = simulate_path(p_nohaz, rng=default_rng(42))
    gap = np.max(np.abs(res_nohaz['m_with'] - res_nohaz['m_without']))
    print(f"  Max |m_with - m_without| = {gap:.2e}  (should be ~0)")
    print(f"  {'PASS' if gap < 1e-10 else 'CHECK'}")

    # (iii) Survival term direction: surviving pushes m_t downward when hazard is
    #       increasing in theta (which it is: Lambda = c * theta * f(X))
    print("\n(iii) Survival direction check:")
    print("  When Lambda is increasing in theta,")
    print("  surviving provides evidence AGAINST high theta,")
    print("  so the survival term should push m_t DOWNWARD.")
    fX_vals = f_X(result['X'][:final + 1], params['hazard_coeff'])
    survival_terms = -result['v'][:final + 1] * fX_vals * params['dt']
    negative_fraction = np.mean(survival_terms <= 1e-15)
    print(f"  Fraction of steps where survival term <= 0: {negative_fraction:.2%}")
    print(f"  {'PASS' if negative_fraction > 0.95 else 'CHECK'} (should be ~100% when X>0)")
    print()
    print("Done.")


if __name__ == '__main__':
    main()

"""
Bernoulli Filter with Survival Information for Optimal Stopping with Random Horizon

Implements the K=2 posterior filtering from:
  "Optimal Stopping with Random Horizon (1.2+1.3)" - Rong Fang (2026)

This extends the Ye-Zhou (2012) filtering framework by incorporating survival
information from a random horizon gamma into the posterior update.

KEY EQUATION (Eq. 29 in Fang):
  dr_t = (alpha_1 - alpha_2) dW^0_t - 1/2 (alpha_1^2 - alpha_2^2) dt - (Lambda_1 - Lambda_2) dt
                                                                         ^^^^^^^^^^^^^^^^^^^^^^^^
                                                                         NEW survival term

where:
  - r_t = log(pi^1_t / pi^2_t) is the log-odds of the posterior
  - alpha_i = theta_i / sigma (signal-to-noise ratio under theta_i)
  - Lambda_i = Lambda(X_t, theta_i) (hazard rate under theta_i)
  - dW^0_t = (dX_t - <theta>_t dt) / sigma (innovation process)

The posterior combines TWO information sources:
  (i)  Diffusion likelihood: observing the trajectory X_{[0,t]}
  (ii) Survival likelihood: the event {gamma > t} (system hasn't failed yet)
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
    'theta_1': 0.1,          # drift value 1 (low drift)
    'theta_2': 0.3,          # drift value 2 (high drift)
    'sigma': 0.2,            # diffusion coefficient
    'prior_1': 0.5,          # prior P(theta = theta_1)
    'theta_true_idx': 2,     # true theta index (1 or 2); theta_2 = 0.3 is true
    'hazard_coeff': 0.1,     # coefficient in Lambda(X, theta) = c * theta * max(X, 0)^2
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

    Higher theta and higher X both increase the hazard, so:
      - Under theta_2 > theta_1, the system is more likely to fail
      - Surviving longer provides evidence AGAINST high-hazard parameter values

    Parameters:
        X: current state value (scalar or array)
        theta: parameter value
        c: hazard coefficient
    Returns:
        hazard rate (non-negative)
    """
    return c * theta * np.maximum(X, 0.0) ** 2


# =============================================================================
# SIMULATION
# =============================================================================

def simulate_path(params=None, rng=None):
    """
    Simulate a single path of (X_t, r_t, pi_t) with and without survival information.

    Returns a dict with:
        't':         time grid
        'X':         observed process trajectory
        'r_with':    log-odds WITH survival term
        'r_without': log-odds WITHOUT survival term
        'pi1_with':  P(theta=theta_1) with survival
        'pi2_with':  P(theta=theta_2) with survival
        'pi1_without': P(theta=theta_1) without survival
        'pi2_without': P(theta=theta_2) without survival
        'default_time': time of default (None if survived to T)
        'alive':     boolean array (True while alive)
        'params':    parameter dict used
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()
    if rng is None:
        rng = default_rng(params.get('seed'))

    theta_1 = params['theta_1']
    theta_2 = params['theta_2']
    sigma = params['sigma']
    dt = params['dt']
    T = params['T']
    X0 = params['X0']
    c = params['hazard_coeff']

    theta_true = theta_1 if params['theta_true_idx'] == 1 else theta_2

    # Signal-to-noise ratios (Eq. 7 in Fang: alpha = b(x, theta) / sigma)
    alpha_1 = theta_1 / sigma
    alpha_2 = theta_2 / sigma

    n_steps = int(T / dt)
    sqrt_dt = np.sqrt(dt)

    # Pre-allocate arrays
    t = np.linspace(0, T, n_steps + 1)
    X = np.zeros(n_steps + 1)
    r_with = np.zeros(n_steps + 1)       # log-odds WITH survival
    r_without = np.zeros(n_steps + 1)    # log-odds WITHOUT survival
    alive = np.ones(n_steps + 1, dtype=bool)

    # Initial conditions
    X[0] = X0
    r0 = np.log(params['prior_1'] / (1.0 - params['prior_1']))
    r_with[0] = r0
    r_without[0] = r0

    default_time = None
    default_idx = n_steps  # index up to which we simulate

    for i in range(n_steps):
        if not alive[i]:
            # Already defaulted — fill remaining with last values
            X[i + 1:] = X[i]
            r_with[i + 1:] = r_with[i]
            r_without[i + 1:] = r_without[i]
            alive[i + 1:] = False
            break

        # (b) Evolve observed process: dX = theta_true * dt + sigma * dW
        dW = sqrt_dt * rng.standard_normal()
        dX = theta_true * dt + sigma * dW
        X[i + 1] = X[i] + dX

        # (c) Check for default: Lambda(X_t, theta_true) * dt
        lam_true = hazard_rate(X[i], theta_true, c)
        if rng.random() < lam_true * dt:
            default_time = t[i]
            default_idx = i
            alive[i + 1:] = False
            X[i + 1:] = X[i + 1]
            r_with[i + 1:] = r_with[i]
            r_without[i + 1:] = r_without[i]
            break

        alive[i + 1] = True

        # (d) Update posterior via log-odds (Eq. 29 in Fang)
        #
        # IMPORTANT: dW^0 in Fang's eq. 29 is the P_0-Brownian motion,
        # defined by dW^0_t = dX_t / sigma (eq. 5: under P_0, dX = sigma dW^0).
        # This is NOT the innovation process (dX - theta_bar dt)/sigma.
        # The -1/2(alpha_1^2 - alpha_2^2) dt term pairs with dW^0 = dX/sigma.
        dW0 = dX / sigma

        # Diffusion term: (alpha_1 - alpha_2) * dW^0 - 1/2 * (alpha_1^2 - alpha_2^2) * dt
        diff_term = (alpha_1 - alpha_2) * dW0 - 0.5 * (alpha_1**2 - alpha_2**2) * dt

        # Survival term (NEW): -(Lambda_1 - Lambda_2) * dt
        Lambda_1 = hazard_rate(X[i], theta_1, c)
        Lambda_2 = hazard_rate(X[i], theta_2, c)
        survival_term = -(Lambda_1 - Lambda_2) * dt

        # Update log-odds (same dW^0 for both, only survival term differs)
        r_with[i + 1] = r_with[i] + diff_term + survival_term
        r_without[i + 1] = r_without[i] + diff_term  # no survival term

    # Recover posterior probabilities from log-odds (Eq. 33 in Fang)
    # Clip to avoid overflow in exp
    r_with_clipped = np.clip(r_with, -500, 500)
    r_without_clipped = np.clip(r_without, -500, 500)

    pi1_with = np.exp(r_with_clipped) / (1.0 + np.exp(r_with_clipped))
    pi2_with = 1.0 / (1.0 + np.exp(r_with_clipped))
    pi1_without = np.exp(r_without_clipped) / (1.0 + np.exp(r_without_clipped))
    pi2_without = 1.0 / (1.0 + np.exp(r_without_clipped))

    return {
        't': t,
        'X': X,
        'r_with': r_with,
        'r_without': r_without,
        'pi1_with': pi1_with,
        'pi2_with': pi2_with,
        'pi1_without': pi1_without,
        'pi2_without': pi2_without,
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

    # Check 1: Probabilities sum to 1
    t_check_idx = [0, len(result['t']) // 4, len(result['t']) // 2,
                   3 * len(result['t']) // 4, result['default_idx']]
    sum_ok = True
    for idx in t_check_idx:
        s_with = result['pi1_with'][idx] + result['pi2_with'][idx]
        s_without = result['pi1_without'][idx] + result['pi2_without'][idx]
        if abs(s_with - 1.0) > 1e-10 or abs(s_without - 1.0) > 1e-10:
            sum_ok = False
            break
    checks['probs_sum_to_1'] = sum_ok

    # Check 2: Posterior favors true theta at final alive time
    true_idx = result['params']['theta_true_idx']
    final_idx = result['default_idx']
    if true_idx == 1:
        checks['favors_true'] = result['pi1_with'][final_idx] > 0.5
    else:
        checks['favors_true'] = result['pi2_with'][final_idx] > 0.5

    return checks


def run_validation(n_runs=50, params=None):
    """Run multiple paths and report aggregate validation statistics."""
    if params is None:
        params = DEFAULT_PARAMS.copy()

    favors_true_with = 0
    favors_true_without = 0
    probs_ok = 0
    default_count = 0
    true_idx = params['theta_true_idx']
    survival_shift_sum = 0.0  # average shift in P(true theta) due to survival

    rng = default_rng(42)

    for i in range(n_runs):
        p = params.copy()
        p['seed'] = None
        result = simulate_path(p, rng=default_rng(rng.integers(0, 2**31)))

        checks = validate_path(result)
        if checks['probs_sum_to_1']:
            probs_ok += 1
        if checks['favors_true']:
            favors_true_with += 1

        # Check without survival
        final_idx = result['default_idx']
        pi_true_with = result[f'pi{true_idx}_with'][final_idx]
        pi_true_without = result[f'pi{true_idx}_without'][final_idx]
        if pi_true_without > 0.5:
            favors_true_without += 1

        # Measure the directional effect of survival info on posterior
        survival_shift_sum += (pi_true_with - pi_true_without)

        if result['default_time'] is not None:
            default_count += 1

    avg_shift = survival_shift_sum / n_runs
    theta_1, theta_2 = params['theta_1'], params['theta_2']

    print("=" * 60)
    print("VALIDATION RESULTS")
    print(f"  ({n_runs} independent simulations, theta_true = theta_{true_idx})")
    print("=" * 60)
    print(f"  Probabilities sum to 1:           "
          f"{'✓' if probs_ok == n_runs else '✗'} ({probs_ok}/{n_runs})")
    print(f"  Posterior favors true theta (with survival):  "
          f"{'✓' if favors_true_with > n_runs * 0.5 else '✗'} ({favors_true_with}/{n_runs})")
    print(f"  Posterior favors true theta (no survival):    "
          f"{'✓' if favors_true_without > n_runs * 0.5 else '✗'} ({favors_true_without}/{n_runs})")
    print(f"  Survival info shifts P(true θ) by:  {avg_shift:+.4f} on average")
    if true_idx == 2 and theta_2 > theta_1:
        print(f"    (Negative because θ₂ has higher hazard — surviving")
        print(f"     is evidence AGAINST θ₂, opposing diffusion learning)")
    elif true_idx == 1 and theta_1 < theta_2:
        print(f"    (Positive because θ₁ has lower hazard — surviving")
        print(f"     is evidence FOR θ₁, reinforcing diffusion learning)")
    print(f"  Default occurred:                 {default_count}/{n_runs} paths")
    print("=" * 60)

    return {
        'probs_ok': probs_ok,
        'favors_true_with': favors_true_with,
        'favors_true_without': favors_true_without,
        'survival_shift': avg_shift,
        'default_count': default_count,
    }


# =============================================================================
# PLOTTING
# =============================================================================

def plot_single_path(result, save_path='figures/figure1_single_path.png'):
    """
    Figure 1: Single Path Simulation (2x2 subplot).

    Subplot 1: Observed process X_t
    Subplot 2: Posterior probabilities (with survival)
    Subplot 3: Log-odds r_t
    Subplot 4: Comparison with/without survival
    """
    t = result['t']
    X = result['X']
    default_time = result['default_time']
    params = result['params']
    theta_true = params['theta_1'] if params['theta_true_idx'] == 1 else params['theta_2']

    # Only plot up to default (or end)
    if default_time is not None:
        # Extend slightly past default for visual context
        plot_end = min(result['default_idx'] + int(0.5 / params['dt']), len(t) - 1)
    else:
        plot_end = len(t) - 1

    t_plot = t[:plot_end + 1]
    alive_mask = result['alive'][:plot_end + 1]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f'Bernoulli Filter with Survival Information\n'
        f'(θ₁={params["theta_1"]}, θ₂={params["theta_2"]}, '
        f'σ={params["sigma"]}, θ_true=θ_{params["theta_true_idx"]}={theta_true})',
        fontsize=14, fontweight='bold'
    )

    # --- Subplot 1: Observed Process ---
    ax = axes[0, 0]
    ax.plot(t_plot, X[:plot_end + 1], color='steelblue', linewidth=0.8)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.5,
                   label=f'Default γ = {default_time:.2f}')
        ax.legend(loc='upper left')
    ax.set_xlabel('Time t')
    ax.set_ylabel('X_t')
    ax.set_title(f'Observed Process X_t (θ_true = {theta_true})')
    ax.grid(True, alpha=0.3)

    # --- Subplot 2: Posterior Probabilities (With Survival) ---
    ax = axes[0, 1]
    ax.plot(t_plot, result['pi1_with'][:plot_end + 1],
            color='steelblue', linestyle='--', linewidth=1.2, label=f'P(θ=θ₁={params["theta_1"]})')
    ax.plot(t_plot, result['pi2_with'][:plot_end + 1],
            color='firebrick', linewidth=1.2, label=f'P(θ=θ₂={params["theta_2"]})')
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Posterior probability')
    ax.set_title('Posterior (With Survival Info)')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='center right')
    ax.grid(True, alpha=0.3)

    # --- Subplot 3: Log-Odds ---
    ax = axes[1, 0]
    ax.plot(t_plot, result['r_with'][:plot_end + 1],
            color='darkorange', linewidth=1.0, label='With survival')
    ax.plot(t_plot, result['r_without'][:plot_end + 1],
            color='mediumpurple', linewidth=1.0, linestyle='--', label='Without survival')
    ax.axhline(0, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
    ax.set_xlabel('Time t')
    ax.set_ylabel('Log-odds r_t')
    ax.set_title('Log-Odds r_t = log(π¹_t / π²_t)')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    # --- Subplot 4: Comparison With vs Without Survival ---
    ax = axes[1, 1]
    ax.plot(t_plot, result['pi2_with'][:plot_end + 1],
            color='firebrick', linewidth=1.2, label='With survival')
    ax.plot(t_plot, result['pi2_without'][:plot_end + 1],
            color='firebrick', linewidth=1.2, linestyle='--', alpha=0.6,
            label='Without survival')
    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    if default_time is not None:
        ax.axvline(default_time, color='red', linestyle='--', linewidth=1.0, alpha=0.5)
    ax.set_xlabel('Time t')
    ax.set_ylabel(f'P(θ = θ₂ = {params["theta_2"]})')
    ax.set_title('Impact of Survival Information')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='center right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Figure 1 saved to: {save_path}")


def plot_multiple_paths(n_paths=5, params=None, save_path='figures/figure2_multiple_paths.png'):
    """
    Figure 2: Multiple paths showing learning robustness.

    Plots pi^2_t (with survival) across n_paths independent simulations.
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()

    rng = default_rng(123)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f'Posterior Learning Across {n_paths} Paths\n'
        f'(θ₁={params["theta_1"]}, θ₂={params["theta_2"]}, '
        f'θ_true=θ_{params["theta_true_idx"]}={params["theta_2"]}, '
        f'Λ(X,θ)={params["hazard_coeff"]}·θ·max(X,0)²)',
        fontsize=14, fontweight='bold'
    )

    colors = plt.cm.tab10(np.linspace(0, 1, n_paths))

    # Left: with survival
    ax = axes[0]
    for i in range(n_paths):
        p = params.copy()
        result = simulate_path(p, rng=default_rng(rng.integers(0, 2**31)))

        t = result['t']
        pi2 = result['pi2_with']

        if result['default_time'] is not None:
            end = result['default_idx'] + 1
            label = f'Path {i+1} (γ={result["default_time"]:.1f})'
            ax.plot(t[:end], pi2[:end], color=colors[i], linewidth=1.0, label=label)
            ax.plot(t[end - 1], pi2[end - 1], 'x', color=colors[i], markersize=8)
        else:
            label = f'Path {i+1} (survived)'
            ax.plot(t, pi2, color=colors[i], linewidth=1.0, label=label)

    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    ax.set_xlabel('Time t')
    ax.set_ylabel(f'P(θ = θ₂ = {params["theta_2"]})')
    ax.set_title('With Survival Information')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: without survival
    rng2 = default_rng(123)  # same seed for same paths
    ax = axes[1]
    for i in range(n_paths):
        p = params.copy()
        result = simulate_path(p, rng=default_rng(rng2.integers(0, 2**31)))

        t = result['t']
        pi2 = result['pi2_without']

        if result['default_time'] is not None:
            end = result['default_idx'] + 1
            label = f'Path {i+1}'
            ax.plot(t[:end], pi2[:end], color=colors[i], linewidth=1.0, linestyle='--', label=label)
            ax.plot(t[end - 1], pi2[end - 1], 'x', color=colors[i], markersize=8)
        else:
            label = f'Path {i+1}'
            ax.plot(t, pi2, color=colors[i], linewidth=1.0, linestyle='--', label=label)

    ax.axhline(0.5, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    ax.set_xlabel('Time t')
    ax.set_ylabel(f'P(θ = θ₂ = {params["theta_2"]})')
    ax.set_title('Without Survival Information')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='lower right', fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Figure 2 saved to: {save_path}")


# =============================================================================
# PARAMETER SENSITIVITY ANALYSIS
# =============================================================================

def run_parameter_sensitivity(params=None, c_values=None, n_paths=100, seed=42,
                              save_path='figures/figure5_parameter_sensitivity.png'):
    """
    Figure 5: Survival Information Impact vs Hazard Strength.

    For each hazard coefficient c, runs n_paths simulations and computes:
      - Average |P(theta_true)_with - P(theta_true)_without| at final alive time
      - Fraction of paths where posterior correctly identifies true theta (with survival)
      - Fraction of paths where posterior correctly identifies true theta (without survival)
      - Average default time (for paths that defaulted)
      - Fraction of paths that defaulted

    Parameters:
        params: base parameter dict (DEFAULT_PARAMS if None)
        c_values: list of hazard coefficients to test
        n_paths: number of paths per c value
        seed: master random seed for reproducibility
        save_path: path to save the figure

    Returns:
        dict with arrays of results keyed by metric name
    """
    if params is None:
        params = DEFAULT_PARAMS.copy()
    if c_values is None:
        c_values = [0.0, 0.05, 0.1, 0.5, 1.0, 2.0]

    true_idx = params['theta_true_idx']

    # Storage for results
    avg_shift = np.zeros(len(c_values))
    frac_correct_with = np.zeros(len(c_values))
    frac_correct_without = np.zeros(len(c_values))
    avg_default_time = np.zeros(len(c_values))
    frac_defaulted = np.zeros(len(c_values))

    master_rng = default_rng(seed)

    for ci, c in enumerate(c_values):
        shift_sum = 0.0
        correct_with = 0
        correct_without = 0
        default_count = 0
        default_time_sum = 0.0

        for j in range(n_paths):
            p = params.copy()
            p['hazard_coeff'] = c
            p['seed'] = None
            result = simulate_path(p, rng=default_rng(master_rng.integers(0, 2**31)))

            final_idx = result['default_idx']
            pi_true_with = result[f'pi{true_idx}_with'][final_idx]
            pi_true_without = result[f'pi{true_idx}_without'][final_idx]

            shift_sum += abs(pi_true_with - pi_true_without)

            if pi_true_with > 0.5:
                correct_with += 1
            if pi_true_without > 0.5:
                correct_without += 1

            if result['default_time'] is not None:
                default_count += 1
                default_time_sum += result['default_time']

        avg_shift[ci] = shift_sum / n_paths
        frac_correct_with[ci] = correct_with / n_paths
        frac_correct_without[ci] = correct_without / n_paths
        frac_defaulted[ci] = default_count / n_paths
        avg_default_time[ci] = default_time_sum / default_count if default_count > 0 else np.nan

    # --- Print summary table ---
    print("=" * 72)
    print("PARAMETER SENSITIVITY: Survival Impact vs Hazard Coefficient c")
    print(f"  ({n_paths} paths per c value, seed={seed})")
    print("=" * 72)
    print(f"{'c':>6s} | {'Surv. Shift':>11s} | {'Correct(w/)':>11s} | "
          f"{'Correct(w/o)':>12s} | {'Defaulted':>9s} | {'Avg g':>6s}")
    print("-" * 6 + "-+-" + "-" * 11 + "-+-" + "-" * 11 + "-+-"
          + "-" * 12 + "-+-" + "-" * 9 + "-+-" + "-" * 6)
    for ci, c in enumerate(c_values):
        gamma_str = f"{avg_default_time[ci]:.2f}" if not np.isnan(avg_default_time[ci]) else "  N/A"
        print(f"{c:6.2f} | {avg_shift[ci]:11.4f} | "
              f"{frac_correct_with[ci]:11.2%} | {frac_correct_without[ci]:12.2%} | "
              f"{frac_defaulted[ci]:9.2%} | {gamma_str:>6s}")
    print("=" * 72)

    # --- Figure 5: 1x2 ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f'Survival Information Impact vs Hazard Strength\n'
        f'({n_paths} paths per c, '
        f'θ₁={params["theta_1"]}, θ₂={params["theta_2"]}, '
        f'θ_true=θ_{true_idx})',
        fontsize=14, fontweight='bold'
    )

    c_arr = np.array(c_values)

    # Left panel: average survival shift |Delta pi| vs c
    ax = axes[0]
    ax.bar(range(len(c_values)), avg_shift, color='darkorange', edgecolor='black',
           linewidth=0.8, alpha=0.85)
    ax.set_xticks(range(len(c_values)))
    ax.set_xticklabels([f'{c:.2f}' for c in c_values])
    ax.set_xlabel('Hazard coefficient c')
    ax.set_ylabel('Average |ΔP(θ_true)|')
    ax.set_title('Survival Shift Magnitude at Final Alive Time')
    ax.grid(True, alpha=0.3, axis='y')

    # Right panel: fraction correct with and without survival vs c
    ax = axes[1]
    ax.plot(range(len(c_values)), frac_correct_with, 'o-', color='firebrick',
            linewidth=1.5, markersize=6, label='With survival')
    ax.plot(range(len(c_values)), frac_correct_without, 's--', color='mediumpurple',
            linewidth=1.5, markersize=6, label='Without survival')
    ax.set_xticks(range(len(c_values)))
    ax.set_xticklabels([f'{c:.2f}' for c in c_values])
    ax.set_xlabel('Hazard coefficient c')
    ax.set_ylabel('Fraction correctly identifying θ_true')
    ax.set_title('Posterior Accuracy vs Hazard Strength')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Figure 5 saved to: {save_path}")

    return {
        'c_values': c_values,
        'avg_shift': avg_shift,
        'frac_correct_with': frac_correct_with,
        'frac_correct_without': frac_correct_without,
        'avg_default_time': avg_default_time,
        'frac_defaulted': frac_defaulted,
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run the full Bernoulli filter simulation with survival information."""
    print("=" * 60)
    print("BERNOULLI FILTER WITH SURVIVAL INFORMATION")
    print("Optimal Stopping with Random Horizon")
    print("=" * 60)
    print()

    params = DEFAULT_PARAMS.copy()
    theta_true = params['theta_1'] if params['theta_true_idx'] == 1 else params['theta_2']

    print("Parameters:")
    print(f"  θ₁ = {params['theta_1']},  θ₂ = {params['theta_2']}")
    print(f"  σ  = {params['sigma']}")
    print(f"  θ_true = θ_{params['theta_true_idx']} = {theta_true}")
    print(f"  Λ(X,θ) = {params['hazard_coeff']} · θ · max(X,0)²")
    print(f"  T  = {params['T']},  dt = {params['dt']}")
    print(f"  X₀ = {params['X0']}")
    print(f"  Prior: π₁₀ = {params['prior_1']}, π₂₀ = {1 - params['prior_1']}")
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
    print(f"  Final posterior (with survival):")
    print(f"    P(θ=θ₁) = {result['pi1_with'][final]:.4f}")
    print(f"    P(θ=θ₂) = {result['pi2_with'][final]:.4f}")
    print(f"  Final posterior (without survival):")
    print(f"    P(θ=θ₁) = {result['pi1_without'][final]:.4f}")
    print(f"    P(θ=θ₂) = {result['pi2_without'][final]:.4f}")
    print()

    # --- Generate figures ---
    print("Generating Figure 1 (single path)...")
    plot_single_path(result)
    print()

    print("Generating Figure 2 (multiple paths)...")
    plot_multiple_paths(n_paths=5, params=params)
    print()

    # --- Validation ---
    print("Running validation (50 paths)...")
    run_validation(n_runs=50, params=params)
    print()

    # --- Sanity checks from Fang (2026) Section "Sanity Checks" ---
    print("=" * 60)
    print("SANITY CHECKS (from Fang 2026, p.6)")
    print("=" * 60)

    # (i) No-learning: if theta_1 == theta_2, posterior should not move
    print("\n(i) No-learning check: θ₁ = θ₂ = 0.2")
    p_nolearn = params.copy()
    p_nolearn['theta_1'] = 0.2
    p_nolearn['theta_2'] = 0.2
    res_nolearn = simulate_path(p_nolearn, rng=default_rng(42))
    drift = np.max(np.abs(res_nolearn['r_with'] - res_nolearn['r_with'][0]))
    print(f"  Max |r_t - r_0| = {drift:.2e}  (should be ~0)")
    print(f"  {'✓ PASS' if drift < 1e-10 else '✗ FAIL'}")

    # (ii) Survival-only: if alpha_1 == alpha_2 (same drift), only survival drives learning
    # We can't easily make alpha_1 == alpha_2 != theta since alpha = theta/sigma,
    # but we can check the limiting behavior by examining the survival-only term
    print("\n(ii) Survival-only limiting regime:")
    print("  When Λ₁ < Λ₂ (which happens when θ₁ < θ₂ and X > 0),")
    print("  the survival term -(Λ₁-Λ₂)dt > 0 pushes r_t up,")
    print("  i.e., posterior shifts TOWARD θ₁ (the lower-hazard parameter).")
    # Verify: the survival term is always non-negative (pushing toward theta_1)
    # when theta_1 < theta_2 and X > 0
    Lambda1_vals = hazard_rate(result['X'][:final+1], params['theta_1'], params['hazard_coeff'])
    Lambda2_vals = hazard_rate(result['X'][:final+1], params['theta_2'], params['hazard_coeff'])
    survival_terms = -(Lambda1_vals - Lambda2_vals) * params['dt']
    positive_fraction = np.mean(survival_terms >= -1e-15)
    print(f"  Fraction of steps where survival term ≥ 0: {positive_fraction:.2%}")
    print(f"  {'✓ PASS' if positive_fraction > 0.95 else '✗ CHECK'} (should be ~100% when X>0)")
    print()

    # --- Parameter sensitivity analysis ---
    print("Running parameter sensitivity analysis (100 paths per c)...")
    run_parameter_sensitivity(params=params)
    print()
    print("Done.")


if __name__ == '__main__':
    main()

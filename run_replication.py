"""
Full replication of Ye & Zhou (2012) Tables II and III.

Structure: Full passes through all parameter sets, updating results after each pass.
- Run 1: All 10 sets of Table II + All 10 sets of Table III → update results.txt
- Run 2: All 10 sets of Table II + All 10 sets of Table III → update results.txt
- ... repeat 20 times

This allows seeing results for ALL parameter sets after each pass.

Columns replicated from paper:
- LB, UB: Partially observable (volatility hidden)
- Full.UB_f: Upper bound with same policy but volatility observable
- Full.LB, Full.UB: Fully observable with improved policy

PARALLELIZATION: Uses multiprocessing to run parameter sets in parallel.
"""

import numpy as np
import json
import os
from datetime import datetime
from numpy.random import default_rng
from multiprocessing import Pool, cpu_count

from optimal_stopping_pomp import (
    StochasticVolatilityModel,
    StochasticVolatilityModelTwoAsset,
    LSMC,
    LSMCTwoAsset,
    FilteringBasedDuality,
    FilteringBasedDualityTwoAsset,
    LSMCFullyObservable,
    LSMCFullyObservableTwoAsset,
    PrimalDualFullyObservable,
    PrimalDualFullyObservableTwoAsset,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

CONFIG = {
    'n_runs': 20,           # Number of full passes (paper uses 20)
    'n_paths_lsmc': 50000,  # LSMC training paths
    'N': 500,               # Outer simulation paths for upper bound
    'm': 500,               # Number of particles (for partially observable)
    'l': 10,                # Subpaths per particle for nested simulation
    'n_subpaths_full': 5000,  # Subpaths for fully observable (paper: m*l = 5000)
    'n_workers': min(8, cpu_count() - 1),  # Parallel workers (leave 1 core free)
    'checkpoint_file': 'checkpoint.json',
    'results_file': 'results.txt',
}

# Parameter sets from Table I
PARAM_SETS = {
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

# Paper's values for comparison - Table II (one asset)
PAPER_TABLE2 = {
    1: {'LB': 3.820, 'UB': 3.820, 'Full_UBf': 3.825, 'Full_LB': 3.820, 'Full_UB': 3.821},
    2: {'LB': 3.853, 'UB': 3.887, 'Full_UBf': 3.954, 'Full_LB': 3.905, 'Full_UB': 3.912},
    3: {'LB': 3.892, 'UB': 4.019, 'Full_UBf': 4.321, 'Full_LB': 4.197, 'Full_UB': 4.209},
    4: {'LB': 5.009, 'UB': 5.216, 'Full_UBf': 5.368, 'Full_LB': 5.297, 'Full_UB': 5.328},
    5: {'LB': 3.881, 'UB': 3.898, 'Full_UBf': 3.995, 'Full_LB': 3.928, 'Full_UB': 3.938},
    6: {'LB': 4.842, 'UB': 4.935, 'Full_UBf': 5.028, 'Full_LB': 4.973, 'Full_UB': 4.997},
    7: {'LB': 3.869, 'UB': 3.870, 'Full_UBf': 3.876, 'Full_LB': 3.871, 'Full_UB': 3.872},
    8: {'LB': 4.632, 'UB': 4.653, 'Full_UBf': 4.704, 'Full_LB': 4.679, 'Full_UB': 4.689},
    9: {'LB': 4.010, 'UB': 4.022, 'Full_UBf': 4.049, 'Full_LB': 4.030, 'Full_UB': 4.044},
    10: {'LB': 5.881, 'UB': 5.902, 'Full_UBf': 5.907, 'Full_LB': 5.896, 'Full_UB': 5.904},
}

# Paper's values for comparison - Table III (two assets)
PAPER_TABLE3 = {
    1: {'LB': 4.027, 'UB': 4.032, 'Full_UBf': 4.068, 'Full_LB': 4.039, 'Full_UB': 4.043},
    2: {'LB': 5.004, 'UB': 5.147, 'Full_UBf': 5.256, 'Full_LB': 5.143, 'Full_UB': 5.222},
    3: {'LB': 5.274, 'UB': 5.378, 'Full_UBf': 5.565, 'Full_LB': 5.467, 'Full_UB': 5.489},
    4: {'LB': 8.045, 'UB': 8.171, 'Full_UBf': 8.289, 'Full_LB': 8.188, 'Full_UB': 8.268},
    5: {'LB': 4.641, 'UB': 4.782, 'Full_UBf': 4.918, 'Full_LB': 4.833, 'Full_UB': 4.870},
    6: {'LB': 7.531, 'UB': 7.638, 'Full_UBf': 7.723, 'Full_LB': 7.606, 'Full_UB': 7.704},
    7: {'LB': 4.429, 'UB': 4.456, 'Full_UBf': 4.514, 'Full_LB': 4.477, 'Full_UB': 4.500},
    8: {'LB': 6.984, 'UB': 7.042, 'Full_UBf': 7.074, 'Full_LB': 6.997, 'Full_UB': 7.080},
    9: {'LB': 5.417, 'UB': 5.428, 'Full_UBf': 5.449, 'Full_LB': 5.431, 'Full_UB': 5.447},
    10: {'LB': 9.084, 'UB': 9.130, 'Full_UBf': 9.138, 'Full_LB': 9.071, 'Full_UB': 9.133},
}


# =============================================================================
# CHECKPOINT MANAGEMENT
# =============================================================================

def create_empty_checkpoint() -> dict:
    """Create empty checkpoint structure."""
    empty_set = {
        'LB': [], 'UB': [],
        'Full_UBf': [], 'Full_LB': [], 'Full_UB': []
    }
    return {
        'runs_completed': 0,
        'table2': {str(i): {k: [] for k in empty_set} for i in range(1, 11)},
        'table3': {str(i): {k: [] for k in empty_set} for i in range(1, 11)},
    }


def load_checkpoint(filepath: str) -> dict:
    """Load checkpoint or create new one."""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return create_empty_checkpoint()


def save_checkpoint(checkpoint: dict, filepath: str):
    """Save checkpoint to file."""
    with open(filepath, 'w') as f:
        json.dump(checkpoint, f, indent=2)


# =============================================================================
# SINGLE PARAMETER SET COMPUTATION
# =============================================================================

def run_single_table2_set(param_set: int, run_idx: int) -> dict:
    """
    Run a single parameter set for Table II (one asset).
    Returns all 5 values: LB, UB, Full_UBf, Full_LB, Full_UB
    """
    params = PARAM_SETS[param_set]
    base_seed = param_set * 10000 + run_idx * 100

    # Create model
    model = StochasticVolatilityModel(
        r=0.05, K=40, delta=0.1, T=10,
        theta=params['theta'], lam=params['lam'],
        gamma=params['gamma'], mu=params['mu'],
        S0=36, X0=params['theta'],
        seed=base_seed
    )

    # --- Partially Observable ---
    # LB: LSMC lower bound
    lsmc = LSMC(model, seed=base_seed + 1)
    coefficients, lb = lsmc.fit(N_paths=CONFIG['n_paths_lsmc'])

    # UB: Filtering-based duality upper bound
    fbd = FilteringBasedDuality(
        model, N=CONFIG['N'], m=CONFIG['m'], l=CONFIG['l'],
        seed=base_seed + 2
    )
    ub, _ = fbd.compute_upper_bound(coefficients, verbose=False)

    # --- Fully Observable ---
    # Full_UBf: Upper bound with SAME policy but volatility observable
    pd_full = PrimalDualFullyObservable(
        model, N=CONFIG['N'], n_subpaths=CONFIG['n_subpaths_full'],
        seed=base_seed + 3
    )
    full_ubf, _ = pd_full.compute_upper_bound(
        coefficients, use_full_stopping_rule=False, verbose=False
    )

    # Full_LB: LSMC with extended basis (includes volatility)
    lsmc_full = LSMCFullyObservable(model, seed=base_seed + 4)
    full_coefficients, full_lb = lsmc_full.fit(N_paths=CONFIG['n_paths_lsmc'])

    # Full_UB: Upper bound with improved policy
    pd_full2 = PrimalDualFullyObservable(
        model, N=CONFIG['N'], n_subpaths=CONFIG['n_subpaths_full'],
        seed=base_seed + 5
    )
    full_ub, _ = pd_full2.compute_upper_bound(
        coefficients, use_full_stopping_rule=True,
        full_coefficients=full_coefficients, verbose=False
    )

    return {
        'LB': lb, 'UB': ub,
        'Full_UBf': full_ubf, 'Full_LB': full_lb, 'Full_UB': full_ub
    }


def run_single_table3_set(param_set: int, run_idx: int) -> dict:
    """
    Run a single parameter set for Table III (two assets).
    Returns all 5 values: LB, UB, Full_UBf, Full_LB, Full_UB
    """
    params = PARAM_SETS[param_set]
    base_seed = 100000 + param_set * 10000 + run_idx * 100

    # Create model
    model = StochasticVolatilityModelTwoAsset(
        r=0.05, K=40, delta=0.1, T=10,
        theta=params['theta'], lam=params['lam'],
        gamma=params['gamma'], mu=params['mu'],
        S0=(36, 36), X0=(params['theta'], params['theta']),
        seed=base_seed
    )

    # --- Partially Observable ---
    lsmc = LSMCTwoAsset(model, seed=base_seed + 1)
    coefficients, lb = lsmc.fit(N_paths=CONFIG['n_paths_lsmc'])

    fbd = FilteringBasedDualityTwoAsset(
        model, N=CONFIG['N'], m=CONFIG['m'], l=CONFIG['l'],
        seed=base_seed + 2
    )
    ub, _ = fbd.compute_upper_bound(coefficients, verbose=False)

    # --- Fully Observable ---
    pd_full = PrimalDualFullyObservableTwoAsset(
        model, N=CONFIG['N'], n_subpaths=CONFIG['n_subpaths_full'],
        seed=base_seed + 3
    )
    full_ubf, _ = pd_full.compute_upper_bound(
        coefficients, use_full_stopping_rule=False, verbose=False
    )

    lsmc_full = LSMCFullyObservableTwoAsset(model, seed=base_seed + 4)
    full_coefficients, full_lb = lsmc_full.fit(N_paths=CONFIG['n_paths_lsmc'])

    pd_full2 = PrimalDualFullyObservableTwoAsset(
        model, N=CONFIG['N'], n_subpaths=CONFIG['n_subpaths_full'],
        seed=base_seed + 5
    )
    full_ub, _ = pd_full2.compute_upper_bound(
        coefficients, use_full_stopping_rule=True,
        full_coefficients=full_coefficients, verbose=False
    )

    return {
        'LB': lb, 'UB': ub,
        'Full_UBf': full_ubf, 'Full_LB': full_lb, 'Full_UB': full_ub
    }


# =============================================================================
# RESULTS OUTPUT
# =============================================================================

def compute_stats(values: list) -> tuple:
    """Compute mean and standard error."""
    if not values:
        return 0.0, 0.0
    arr = np.array(values)
    mean = np.mean(arr)
    se = np.std(arr) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, se


def write_results(checkpoint: dict, output_file: str):
    """Write current results to file."""
    n_runs = checkpoint['runs_completed']

    with open(output_file, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write("REPLICATION OF Ye & Zhou (2012)\n")
        f.write("Optimal Stopping of Partially Observable Markov Processes\n")
        f.write("=" * 120 + "\n\n")

        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Runs completed: {n_runs}/{CONFIG['n_runs']}\n")
        f.write(f"Parameters: N={CONFIG['N']}, m={CONFIG['m']}, l={CONFIG['l']}\n\n")

        # Table II
        f.write("-" * 120 + "\n")
        f.write("TABLE II: American Put Option on ONE Asset (r=0.05, K=40, δ=0.1, T=10, S0=36)\n")
        f.write("-" * 120 + "\n\n")

        f.write("                    |     Volatility NOT Observable      |        Volatility Directly Observable\n")
        f.write(f"{'Set':<4} {'θ':>7} {'λ':>5} {'γ':>5} {'μ':>5} |")
        f.write(f"{'LB':>10} {'UB':>10} |")
        f.write(f"{'Full.UBf':>10} {'Full.LB':>10} {'Full.UB':>10}\n")
        f.write("-" * 120 + "\n")

        for i in range(1, 11):
            p = PARAM_SETS[i]
            paper = PAPER_TABLE2[i]
            data = checkpoint['table2'][str(i)]

            lb_m, lb_se = compute_stats(data['LB'])
            ub_m, ub_se = compute_stats(data['UB'])
            fubf_m, fubf_se = compute_stats(data['Full_UBf'])
            flb_m, flb_se = compute_stats(data['Full_LB'])
            fub_m, fub_se = compute_stats(data['Full_UB'])

            f.write(f"{i:<4} {p['theta']:>7.3f} {p['lam']:>5.1f} {p['gamma']:>5.1f} {p['mu']:>5.1f} |")
            if n_runs > 0:
                f.write(f" {lb_m:>5.3f}({lb_se:.3f})")
                f.write(f" {ub_m:>5.3f}({ub_se:.3f}) |")
                f.write(f" {fubf_m:>5.3f}({fubf_se:.3f})")
                f.write(f" {flb_m:>5.3f}({flb_se:.3f})")
                f.write(f" {fub_m:>5.3f}({fub_se:.3f})\n")
            else:
                f.write("        -          - |        -          -          -\n")

        f.write("\nPaper values:\n")
        f.write(f"{'Set':<4} |{'LB':>10} {'UB':>10} |{'Full.UBf':>10} {'Full.LB':>10} {'Full.UB':>10}\n")
        for i in range(1, 11):
            paper = PAPER_TABLE2[i]
            f.write(f"{i:<4} |{paper['LB']:>10.3f} {paper['UB']:>10.3f} |")
            f.write(f"{paper['Full_UBf']:>10.3f} {paper['Full_LB']:>10.3f} {paper['Full_UB']:>10.3f}\n")

        # Table III
        f.write("\n" + "-" * 120 + "\n")
        f.write("TABLE III: American Put Option on MINIMUM of TWO Assets (r=0.05, K=40, δ=0.1, T=10, S0=(36,36))\n")
        f.write("-" * 120 + "\n\n")

        f.write("                    |     Volatility NOT Observable      |        Volatility Directly Observable\n")
        f.write(f"{'Set':<4} {'θ':>7} {'λ':>5} {'γ':>5} {'μ':>5} |")
        f.write(f"{'LB':>10} {'UB':>10} |")
        f.write(f"{'Full.UBf':>10} {'Full.LB':>10} {'Full.UB':>10}\n")
        f.write("-" * 120 + "\n")

        for i in range(1, 11):
            p = PARAM_SETS[i]
            paper = PAPER_TABLE3[i]
            data = checkpoint['table3'][str(i)]

            lb_m, lb_se = compute_stats(data['LB'])
            ub_m, ub_se = compute_stats(data['UB'])
            fubf_m, fubf_se = compute_stats(data['Full_UBf'])
            flb_m, flb_se = compute_stats(data['Full_LB'])
            fub_m, fub_se = compute_stats(data['Full_UB'])

            f.write(f"{i:<4} {p['theta']:>7.3f} {p['lam']:>5.1f} {p['gamma']:>5.1f} {p['mu']:>5.1f} |")
            if n_runs > 0:
                f.write(f" {lb_m:>5.3f}({lb_se:.3f})")
                f.write(f" {ub_m:>5.3f}({ub_se:.3f}) |")
                f.write(f" {fubf_m:>5.3f}({fubf_se:.3f})")
                f.write(f" {flb_m:>5.3f}({flb_se:.3f})")
                f.write(f" {fub_m:>5.3f}({fub_se:.3f})\n")
            else:
                f.write("        -          - |        -          -          -\n")

        f.write("\nPaper values:\n")
        f.write(f"{'Set':<4} |{'LB':>10} {'UB':>10} |{'Full.UBf':>10} {'Full.LB':>10} {'Full.UB':>10}\n")
        for i in range(1, 11):
            paper = PAPER_TABLE3[i]
            f.write(f"{i:<4} |{paper['LB']:>10.3f} {paper['UB']:>10.3f} |")
            f.write(f"{paper['Full_UBf']:>10.3f} {paper['Full_LB']:>10.3f} {paper['Full_UB']:>10.3f}\n")

        f.write("\n" + "=" * 120 + "\n")
        f.write("NOTES:\n")
        f.write("- Values shown as mean(std_error)\n")
        f.write("- LB = Lower Bound, UB = Upper Bound\n")
        f.write("- Full.UBf = UB with same policy but volatility observable\n")
        f.write("- Full.LB/Full.UB = Bounds with improved policy using volatility\n")
        f.write("=" * 120 + "\n")


# =============================================================================
# PARALLEL EXECUTION HELPERS
# =============================================================================

def _run_table2_worker(args):
    """Worker function for parallel Table II computation."""
    param_set, run_idx = args
    print(f"    [Worker starting Set {param_set}...]", flush=True)
    result = run_single_table2_set(param_set, run_idx)
    print(f"    [Worker finished Set {param_set}]", flush=True)
    return param_set, result


def _run_table3_worker(args):
    """Worker function for parallel Table III computation."""
    param_set, run_idx = args
    print(f"    [Worker starting Set {param_set}...]", flush=True)
    result = run_single_table3_set(param_set, run_idx)
    print(f"    [Worker finished Set {param_set}]", flush=True)
    return param_set, result


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_full_pass(checkpoint: dict, run_idx: int, checkpoint_file: str):
    """Run one full pass through all parameter sets (parallelized)."""
    print(f"\n{'='*70}")
    print(f"RUN {run_idx + 1}/{CONFIG['n_runs']} (using {CONFIG['n_workers']} parallel workers)")
    print(f"{'='*70}")

    # Table II - Parallel
    print("\n--- Table II: One Asset (parallel) ---")
    print(f"  Running all 10 parameter sets in parallel...")

    table2_args = [(param_set, run_idx) for param_set in range(1, 11)]

    with Pool(processes=CONFIG['n_workers']) as pool:
        table2_results = pool.map(_run_table2_worker, table2_args)

    # Store results and print
    for param_set, results in table2_results:
        for key in results:
            checkpoint['table2'][str(param_set)][key].append(results[key])
        params = PARAM_SETS[param_set]
        print(f"  Set {param_set}: LB={results['LB']:.3f}, UB={results['UB']:.3f}, "
              f"Full.UBf={results['Full_UBf']:.3f}, Full.LB={results['Full_LB']:.3f}, Full.UB={results['Full_UB']:.3f}")

    # Table III - Parallel
    print("\n--- Table III: Two Assets (parallel) ---")
    print(f"  Running all 10 parameter sets in parallel...")

    table3_args = [(param_set, run_idx) for param_set in range(1, 11)]

    with Pool(processes=CONFIG['n_workers']) as pool:
        table3_results = pool.map(_run_table3_worker, table3_args)

    # Store results and print
    for param_set, results in table3_results:
        for key in results:
            checkpoint['table3'][str(param_set)][key].append(results[key])
        params = PARAM_SETS[param_set]
        print(f"  Set {param_set}: LB={results['LB']:.3f}, UB={results['UB']:.3f}, "
              f"Full.UBf={results['Full_UBf']:.3f}, Full.LB={results['Full_LB']:.3f}, Full.UB={results['Full_UB']:.3f}")

    # Update run count
    checkpoint['runs_completed'] = run_idx + 1

    # Save checkpoint
    save_checkpoint(checkpoint, checkpoint_file)
    print(f"\n[Checkpoint saved to {checkpoint_file}]")

    # Update results file
    write_results(checkpoint, CONFIG['results_file'])
    print(f"[Results updated in {CONFIG['results_file']}]")


def main():
    import sys

    checkpoint_file = CONFIG['checkpoint_file']
    results_file = CONFIG['results_file']

    # Load existing checkpoint
    checkpoint = load_checkpoint(checkpoint_file)
    runs_done = checkpoint['runs_completed']

    print("=" * 70)
    print("REPLICATION OF Ye & Zhou (2012)")
    print("Full pass structure: All sets per run, then repeat")
    print("PARALLELIZED: Running parameter sets in parallel")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Total runs: {CONFIG['n_runs']}")
    print(f"  Runs completed: {runs_done}")
    print(f"  Parallel workers: {CONFIG['n_workers']} (of {cpu_count()} cores)")
    print(f"  LSMC paths: {CONFIG['n_paths_lsmc']}")
    print(f"  Upper bound: N={CONFIG['N']}, m={CONFIG['m']}, l={CONFIG['l']}")
    print(f"  Checkpoint: {checkpoint_file}")
    print(f"  Results: {results_file}")

    # Handle command line args
    if len(sys.argv) > 1:
        if sys.argv[1] == 'status':
            print(f"\nProgress: {runs_done}/{CONFIG['n_runs']} runs completed")
            if runs_done > 0:
                print("\nCurrent averages available in results.txt")
            return
        elif sys.argv[1] == 'reset':
            if os.path.exists(checkpoint_file):
                os.remove(checkpoint_file)
            if os.path.exists(results_file):
                os.remove(results_file)
            print("Reset complete.")
            return
        elif sys.argv[1] == 'results':
            write_results(checkpoint, results_file)
            print(f"Results written to {results_file}")
            return

    # Run remaining passes
    if runs_done >= CONFIG['n_runs']:
        print("\nAll runs already completed!")
        return

    print(f"\nStarting from run {runs_done + 1}...")

    for run_idx in range(runs_done, CONFIG['n_runs']):
        run_full_pass(checkpoint, run_idx, checkpoint_file)

    print("\n" + "=" * 70)
    print("REPLICATION COMPLETE!")
    print(f"Final results saved to: {results_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()

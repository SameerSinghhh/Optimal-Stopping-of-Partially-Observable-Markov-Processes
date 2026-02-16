# Optimal Stopping with Random Horizon: Posterior Filtering and Numerical Experiments

REU Project — Michigan CS, February 2026

## Overview

We study optimal stopping problems where the agent observes a diffusion process with unknown drift parameter theta and faces a random horizon gamma whose intensity depends on theta. The agent learns about theta from two sources: (i) the observed diffusion trajectory, and (ii) the event of survival.

We derive posterior update formulas for three prior families and validate them through numerical experiments:

1. **K-point priors** (including Bernoulli K=2) — finite-dimensional log-odds filter
2. **Gaussian priors** — Kalman-Bucy filter with survival correction
3. **Arbitrary priors** — K-point discretization converging to exact solutions

## Repository Structure

```
├── bernoulli_filter_with_survival.py    # K=2 Bernoulli filter (Section 3/6)
├── gaussian_filter_with_survival.py     # Gaussian conjugate filter (Section 4/7)
├── arbitrary_prior_convergence.py       # K-point approximation of arbitrary priors (Section 5/9)
├── optimal_stopping_pomp.py             # Ye-Zhou (2012) replication: particle filtering + duality
├── run_replication.py                   # 20-run replication driver with checkpointing
├── optimal_stopping_random_horizon.tex  # Paper (LaTeX)
├── figures/                             # All generated figures
│   ├── figure1_single_path.png          # Bernoulli filter: single path
│   ├── figure2_multiple_paths.png       # Bernoulli filter: 5 paths
│   ├── figure3_gaussian_single.png      # Gaussian filter: single path
│   ├── figure4_gaussian_multi.png       # Gaussian filter: 5 paths
│   ├── figure5_parameter_sensitivity.png # Survival shift vs hazard coefficient
│   ├── figure6_arbitrary_prior_convergence.png  # K-point convergence to Gaussian
│   └── figure7_convergence_rate.png     # Averaged convergence rate over 20 paths
├── readings/                            # Reference papers
├── checkpoint.json                      # Ye-Zhou replication checkpoint
├── results.txt                          # Ye-Zhou replication results
└── explanation.txt                      # Math-to-code explanation for Ye-Zhou
```

## Quick Start

```bash
# Run the Bernoulli filter (Figures 1-2, 5)
python bernoulli_filter_with_survival.py

# Run the Gaussian filter (Figures 3-4)
python gaussian_filter_with_survival.py

# Run the arbitrary prior convergence experiment (Figures 6-7)
python arbitrary_prior_convergence.py
```

## Key Results

### Bernoulli Filter (K=2)
- Posterior correctly identifies true theta in 92% of paths (with survival), 94% (without)
- Survival shifts posterior by ~2.4% away from high-hazard parameter
- Validates the survival-diffusion tension: diffusion dominates but survival opposes

### Gaussian Filter
- Variance follows Riccati equation exactly (error < 1e-4 vs closed form)
- Survival correction is small (~1e-5 per step) due to small v0 and hazard coefficient
- Posterior mean converges toward theta_true with narrowing credible bands

### Arbitrary Prior Convergence
- K-point discretization of Gaussian prior converges to exact Gaussian filter
- Max error: ~0.02 (K=3) → ~3e-4 (K=100)
- Convergence rate: approximately O(1/K), verified across 20 independent paths

## The Mathematics

### Problem Setup
- Observed process: dX_t = theta dt + sigma dW_t
- Unknown parameter: theta with prior pi_0
- Random horizon: P(gamma > t | theta, X) = exp(-integral Lambda(X_s, theta) ds)
- Hazard rate: Lambda(X, theta) = c * theta * max(X, 0)^2

### Posterior Update
The unnormalized posterior weight combines diffusion and survival likelihoods:

```
Z_t(theta) = L_t^diff(theta) * exp(-integral_0^t Lambda(X_s, theta) ds)
```

where L_t^diff is the Girsanov likelihood ratio.

### Three Filter Implementations

| | Bernoulli (K=2) | Gaussian | Arbitrary |
|---|---|---|---|
| State | log-odds r_t | mean m_t, variance v_t | K weights pi_k |
| Diffusion | (alpha_1-alpha_2) dW^0 | (v_t/sigma) dI_t | alpha_k dX/sigma |
| Survival | -(Lambda_1-Lambda_2) dt | -v_t f(X_t) dt | -Lambda_k dt |
| Closed form? | Yes | Yes | Approximate (K→∞) |

## Ye-Zhou (2012) Replication

The repo also includes a full replication of Ye & Zhou's filtering-based duality approach for pricing American options under partially observable stochastic volatility.

```bash
# Full replication (20 runs, ~20-30 hours)
python run_replication.py

# Quick single-run test
python optimal_stopping_pomp.py quick
```

## References

1. Ye, F. & Zhou, E. (2012). "Optimal Stopping of Partially Observable Markov Processes: A Filtering-Based Duality Approach." IEEE Trans. Automatic Control.
2. Fang, R. (2026). "Optimal Stopping with Random Horizon." Working paper.
3. Haugh, M. & Kogan, L. (2004). "Pricing American Options: A Duality Approach." Operations Research.

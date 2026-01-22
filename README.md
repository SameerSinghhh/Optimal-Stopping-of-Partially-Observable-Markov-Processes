# Optimal Stopping of Partially Observable Markov Processes

Implementation of the paper:
> **"Optimal Stopping of Partially Observable Markov Processes: A Filtering-Based Duality Approach"**
> Fan Ye and Enlu Zhou (2012)

## What This Code Does

This code prices **American put options** when the market volatility is **hidden** (not directly observable). Instead of knowing the exact volatility, we can only infer it from observing stock prices over time.

### The Problem in Simple Terms

Imagine you own a put option that gives you the right to sell a stock at a fixed price (strike price). You need to decide **when** to exercise this option to maximize your profit. The challenge:

1. **The volatility changes randomly over time** (stochastic volatility)
2. **You can't directly see the volatility** - you only see the stock price
3. **You must decide when to exercise** based only on what you can observe

This is called an **optimal stopping problem under partial observation**.

## Key Concepts

### Hidden Markov Model

The market has two components:

```
Hidden State (X_t):     Log-volatility - you CANNOT see this
                        Controls how "jumpy" the stock price is

Observable State (S_t): Stock price - you CAN see this
```

The volatility follows a mean-reverting process (Ornstein-Uhlenbeck), meaning it tends to return to a long-term average level.

### Lower and Upper Bounds

Since finding the exact optimal solution is computationally intractable, this method finds **bounds** on the true option price:

- **Lower Bound (LB)**: Uses a suboptimal exercise strategy (LSMC method). The true price is at least this much.
- **Upper Bound (UB)**: Uses martingale duality with particle filtering. The true price is at most this much.

**The true option price lies between LB and UB.** A smaller gap means a more accurate estimate.

## The Mathematics

### Stock Price Dynamics (What You Observe)

```
S_{t+1} = S_t × exp((r - σ²/2)δ + σ × μ × √δ × Z¹)
```

Where:
- `S_t` = stock price at time t
- `r` = interest rate (0.05 = 5% per year)
- `σ = exp(X_t)` = volatility (derived from hidden state)
- `δ` = time step (0.1 = 1/10 of a year)
- `μ` = observation noise parameter
- `Z¹` = random normal noise

### Volatility Dynamics (Hidden)

```
X_{t+1} = X_t × e^{-λδ} + θ(1 - e^{-λδ}) + γ × √(...) × Z²
```

Where:
- `X_t` = log-volatility at time t
- `θ` = long-term mean level
- `λ` = mean-reversion rate (how fast volatility returns to θ)
- `γ` = volatility of volatility
- `Z²` = random noise with variance μ²

### Put Option Payoff

For a single asset:
```
Payoff at time t = max(0, exp(-r×δ×t) × (K - S_t))
```

For two assets (minimum):
```
Payoff at time t = max(0, exp(-r×δ×t) × (K - min(S¹_t, S²_t)))
```

Where `K = 40` is the strike price.

## The Algorithms

### 1. Particle Filtering (Algorithm 2)

**Purpose**: Estimate the hidden volatility from observed stock prices.

**How it works**:
1. Maintain many "particles" (guesses about the current volatility)
2. When new stock price is observed, update particles:
   - Predict: Move each particle forward using volatility dynamics
   - Weight: Particles that better explain the observed stock price get higher weights
   - Resample: Select particles based on weights (good guesses survive)

### 2. LSMC - Least Squares Monte Carlo

**Purpose**: Find a "good enough" exercise strategy to get a lower bound.

**How it works**:
1. Simulate many stock price paths
2. Work backwards from the end (dynamic programming)
3. At each time step, use regression to estimate "continuation value" (expected payoff if you wait)
4. Exercise rule: Stop if immediate payoff > continuation value

### 3. Nested Simulation (Algorithm 3)

**Purpose**: Compute the martingale differences needed for the upper bound.

**How it works**:
1. For each particle at time t-1, simulate future paths and compute expected payoff
2. For each particle at time t, simulate future paths and compute expected payoff
3. The difference forms a martingale increment

### 4. Filtering-Based Duality (Algorithm 1)

**Purpose**: Compute the upper bound.

**How it works**:
1. Generate observation paths
2. Run particle filtering to estimate volatility distribution
3. Compute martingale differences using nested simulation
4. Upper bound = Expected value of max over time of (payoff - martingale)

## Parameters

### Fixed Parameters (from paper)

| Parameter | Value | Meaning |
|-----------|-------|---------|
| r | 0.05 | Interest rate (5% per year) |
| K | 40 | Strike price |
| δ | 0.1 | Time step (1/10 year) |
| T | 10 | Number of exercise opportunities |
| S₀ | 36 | Initial stock price |

### Variable Parameters (10 sets tested)

| Parameter | Meaning | Range |
|-----------|---------|-------|
| θ | Long-term mean of log-volatility | log(0.1) to log(0.3) |
| λ | Mean-reversion rate | 0.5 to 2.0 |
| γ | Volatility of volatility | 0.3 to 1.0 |
| μ | Observation noise | 0.3 or 1.0 |

**Note**: θ = log(0.2) means the long-term volatility is 20% (σ = exp(log(0.2)) = 0.2).

## Usage

```bash
# Quick test (fast, reduced parameters)
python optimal_stopping_pomp.py quick

# Run Table II only (one asset) - creates results.txt
python optimal_stopping_pomp.py table2

# Run Table III only (two assets) - APPENDS to results.txt
python optimal_stopping_pomp.py table3

# Run both tables
python optimal_stopping_pomp.py full
```

## Output

Results are saved to `results.txt` with:
- Our computed LB and UB values
- Paper's original values for comparison
- The gap between UB and LB (smaller = better)

## File Structure

```
optimal_stopping_pomp.py   # Main implementation
results.txt                # Output file with computed results
README.md                  # This file
OSPO_Nov08_2012.pdf       # Original paper
```

## Code Structure

| Class | Purpose |
|-------|---------|
| `StochasticVolatilityModel` | One-asset model (equations 19-20) |
| `StochasticVolatilityModelTwoAsset` | Two-asset model for Table III |
| `ParticleFilter` | Algorithm 2: Estimate hidden volatility |
| `LSMC` | Least-Squares Monte Carlo for lower bound |
| `NestedSimulation` | Algorithm 3: Martingale differences |
| `FilteringBasedDuality` | Algorithm 1: Upper bound computation |

## Why This Matters

1. **Realistic modeling**: Real markets have unobservable volatility
2. **Better pricing**: Accounts for uncertainty in volatility estimation
3. **Quality measure**: The gap between LB and UB tells you how good your estimate is
4. **Flexibility**: Can be applied to any optimal stopping problem with partial observations

## Computational Notes

- Full replication takes ~15-30 minutes per table
- Uses Monte Carlo simulation (results vary slightly between runs)
- Reduced parameters used for speed (paper uses N=500, m=500; we use N=100, m=200)

## References

- Ye, F., & Zhou, E. (2012). Optimal Stopping of Partially Observable Markov Processes: A Filtering-Based Duality Approach.
- Longstaff, F. A., & Schwartz, E. S. (2001). Valuing American options by simulation: A simple least-squares approach.
- Rogers, L. C. G. (2002). Monte Carlo valuation of American options.

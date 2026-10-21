# Portfolio Optimization based on MPT from Scratch

## Summary

This project implements **Modern Portfolio Theory (MPT)** entirely from first principles. Unlike standard implementations that rely on black-box solvers (like `scipy.optimize`) or pre-built covariance wrappers (`pandas.cov`), this engine builds the mathematical core from scratch using **Linear Algebra** and **Multivariable Calculus**.

The system features a custom **Projected Gradient Descent** optimizer that solves for the **Pareto Optimal Boundary** (Efficient Frontier) and identifies the **Tangency Portfolio** (Maximum Sharpe Ratio) under strict real-world constraints.

---

## Mathematical Framework

The core value of this project lies in the explicit implementation of quantitative risk models without relying on high-level abstractions.

### 1\. Risk Modeling (Linear Algebra)

Risk is modeled not as a single number, but as the interaction between asset variances and their pairwise correlations. I implemented the **Covariance Matrix ($\Sigma$)** estimator directly via matrix multiplication of centered returns:

$$\Sigma = \frac{1}{T-1} (R - \mu)^T \cdot (R - \mu)$$

- $R$: Matrix of asset returns ($T \times N$)
- $\mu$: Vector of mean returns ($1 \times N$)
- $T$: Number of time periods

The **Portfolio Variance ($\sigma^2_p$)** is then derived via the quadratic form:

$$\sigma^2_p = w^T \cdot \Sigma \cdot w$$

### 2\. The Custom Solver (Calculus)

A bespoke `CustomOptimizer` class implements **Projected Gradient Ascent** to maximize the Sharpe Ratio. This replaces generic quadratic programming solvers with a domain-specific iterative learner.

- **Numerical Differentiation:** The gradient ($\nabla f$) of the objective function is estimated using **Finite Difference Methods**:
  $$\frac{\partial f}{\partial w_i} \approx \frac{f(w_i + h) - f(w_i)}{h}$$

- **Constraint Handling (Euclidean Projection):**
  Constraints are enforced geometrically at each step of the descent to ensure a valid portfolio:

  1.  **No-Shorting Constraint:** $w_i = \max(0, w_i)$ (Projection onto the non-negative orthant).
  2.  **Budget Constraint:** $w = \frac{w}{\sum w_i}$ (Projection onto the simplex).

### 3\. Tracing the Efficient Frontier

The **Pareto Optimal Boundary** or the **Efficient Frontier** is constructed by solving a sequence of constrained minimization problems. We minimize volatility for a vector of target returns ($R_{target}$) using a **Penalty Method** (Lagrange Multiplier approach):

$$\text{Cost} = w^T \Sigma w + \lambda (w^T \mu - R_{target})^2$$

---

## Key Results & Visualizations

The engine generates a **Risk/Return Chart** that validates the optimizer against a Monte Carlo simulation of the feasible region.

### Verified Results (data from 2020-01-01, 1,491 trading days)

| Check | Result |
| --- | --- |
| Custom covariance vs `pandas.DataFrame.cov()` | Absolute difference **1.4e-17** (matches) |
| Custom optimizer vs SciPy SLSQP (8 large-cap stocks) | Sharpe **1.3510** vs **1.3543** (difference 0.003) |
| Best of 10,000 random portfolios (same universe) | Sharpe **1.3183**, below the optimizer's 1.3510 |
| Max-Sharpe portfolio on the 8-asset multi-asset universe | Sharpe **1.59** |

Tangency allocation for the multi-asset universe (AAPL, NVDA, JPM, JNJ, XOM, GLD, TLT, IEF): NVDA 53.3%, GLD 24.2%, JNJ 13.5%, IEF 5.2%, XOM 3.9%. All other assets are driven to zero weight.

These are in-sample figures (the weights are fit on the same history they are evaluated on), with a 2% risk-free rate assumed in the verification notebook.

### 1\. The Efficient Frontier

The chart below demonstrates the system's ability to find the mathematical limit of risk efficiency.

- **Blue/Green Cloud:** 10,000 random portfolios representing the Feasible Region.
- **Black Dashed Line:** The calculated **Mean-Variance Optimal Boundary** or the **Efficient Frontier**.
- **Gold Star:** The **Tangency Portfolio** (Maximum Sharpe Ratio), found via Gradient Ascent.
- **Stocks Input:** 'AAPL', 'NVDA', 'JPM', 'JNJ', 'XOM', 'GLD', 'TLT', 'IEF'

![Efficient Frontier chart](/reports/final_chart.png)

### 2\. Optimal Allocation

The optimizer performs feature selection by zeroing out inefficient assets. The final allocation represents the mathematically optimal mix for the given time period.

![Efficient Frontier chart](/reports/optimal_allocation_pie.png)

---

## System Architecture

```text
Portfolio-Optimization/
│
├── src/
│   ├── linear_algebra.py   # Linear Algebra Engine (Covariance, Variance, Returns)
│   ├── optimizer.py        # Gradient Descent Solver & Penalty Optimization
│   ├── simulation.py       # Monte Carlo Simulation for Feasible Region mapping
│   └── data_loader.py      # Data Ingestion & Cleaning
│
├── notebooks/
│   ├── verify.ipynb        # Checking my maths vs pre-defined functions
│   └── main.ipynb          # Full Analysis & Visualization Dashboard
│
├── reports/
|   ├── final_chart.png
│   └── optimal_allocation_pie.png
└── requirements.txt
```

## Usage

1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Run the Analysis:**
    Launch the main notebook and update the tickers list to your chosen stocks and run to fetch data, run the solver, and generate the dashboard.
    ```bash
    jupyter notebook notebooks/main.ipynb
    ```

## Tech Stack

- **NumPy:** Core Matrix operations and Linear Algebra.
- **YFinance:** Market data ingestion.
- **Matplotlib:** Scientific visualization.
- **Pandas:** Time-series data structuring.

## License

This project is open-source and available under the [MIT License](https://www.google.com/search?q=LICENSE).

import numpy as np
import pandas as pd

class MonteCarloEngine:
    def __init__(self, FinMath):
        """
        Monte Carlo Simulation Engine for Portfolio Optimization. Generates random portfolios to visualize the 'Feasible Region'.
        
        Args:
            FinMath: Instance of your linear_algebra.FinancialMath class
        """
        self.FinMath = FinMath

    def run(self, num_portfolios=10000):
        """
        Runs the Monte Carlo Simulation to generate random portfolios.
        
        Args:
            num_portfolios: Number of random portfolios to simulate
        Returns:
            A DataFrame with Portfolio Returns, Volatilities, and Weights
        """
        results = []

        num_assets = len(self.FinMath.asset_names)

        print(f"Simulating {num_portfolios} random portfolios...")

        for _ in range(num_portfolios):
            # 1. Generate Random Weights
            # We use Dirichlet distribution or simple random + normalize
            weights = np.random.random(num_assets)
            weights /= np.sum(weights)  # Normalize to sum to 1

            # 2. Calculate Portfolio Return and Variance
            ret = self.FinMath.get_portfolio_return(weights)
            var = self.FinMath.get_portfolio_variance(weights)
            vol = np.sqrt(var * 252)  # Annualize

            # 3. Calculate Sharpe Ratio (Assuming Risk-free rate = 2%)
            sharpe_ratio = (ret - 0.02) / vol

            # 3. Store the results
            results.append({
                'Return': ret,
                'Volatility': vol,
                'Sharpe': sharpe_ratio,
                'Weights': weights
            })

        return pd.DataFrame(results)
import numpy as np

class CustomOptimizer:
    def __init__(self, FinMath, learning_rate=0.01, iterations=10000):
        """
        A 'Gradient Ascent' optimizer built from scratch.
        
        Args:
            FinMath: Instance of your linear_algebra.FinancialMath class
            learning_rate: Size of the step to take (Alpha)
            iterations: How many steps to take
        """
        self.FinMath = FinMath
        self.lr = learning_rate
        self.iters = iterations
        self.rf_rate = 0.02

    def _get_sharpe_ratio(self, weights):
        """
        Calculates the Sharpe Ratio for given weights.
        
        Math: SR = (Return - RiskFreeRate)/Volatility
              SR = (Rp - Rf) / StdDev(Rp)
        
        Where:
        Rp = Portfolio Return
        Rf = Risk-free Rate
        StdDev(Rp) = Standard Deviation of Portfolio Returns
        """
        ret = self.FinMath.get_portfolio_return(weights)
        var = self.FinMath.get_portfolio_variance(weights)
        vol = np.sqrt(var * 252) + 1e-9  # Annualize and avoid division by zero
        sharpe_ratio = (ret - self.rf_rate) / vol
        return sharpe_ratio
    
    def _calc_gradient(self, weights):
        """
        Calculates the partial derivative (slope) of the Sharpe Ratio with respect to EACH weight using differentiation.
        
        Math: f'(x) ≈ (f(x+h) - f(x-h)) / 2h
        This tells us which direction to move each weight to improve the score.
        """
        h = 1e-5  # Small change
        gradients = np.zeros_like(weights)
        current_sr = self._get_sharpe_ratio(weights)

        for i in range(len(weights)):
            # Create a nudged weight vector
            weights_n = weights.copy()
            weights_n[i] += h

            #Calculate Sharpe Ratio for nudged weights
            sr_n = self._get_sharpe_ratio(weights_n)

            # The Gradient (Slope) = Change in Y / Change in X
            gradients[i] = (sr_n - current_sr) / h
        
        return gradients
    
    def optimize(self):
        """
        Optimize the portfolio weights to maximize the Sharpe Ratio using Projected Gradient Ascent.
        
        Steps:
        1. Initialize weights equally
        2. For each iteration:
           a. Calculate the gradient of the Sharpe Ratio
           b. Update weights in the direction of the gradient
           c. Enforce Constraints and Normalize weights to sum to 1
        3. Return optimized weights
        """
        num_assets = len(self.FinMath.asset_names)

        # 1. Initialize weights equally
        weights = np.array([1.0 / num_assets] * num_assets)

        print("Starting Optimization ({self.iters} iterations)...")

        for iter in range(self.iters):
            # a. Calculate Gradient
            gradients = self._calc_gradient(weights)

            # b. Update Weights
            weights = weights + (self.lr * gradients)

            # c. Enforce Constraints: No negative weights (No Short Selling)
            weights[weights < 0] = 0

            # Normalize Weights to sum to 1
            weights = weights / np.sum(weights)

            if iter % 1000 == 0:
                current_sr = self._get_sharpe_ratio(weights)
                print(f"Iteration {iter}: Sharpe Ratio = {current_sr:.6f}")

        final_sr = self._get_sharpe_ratio(weights)
        print(f"Optimization Complete! Final Sharpe Ratio = {final_sr:.6f}")

        return weights
    
    def minimize_volatility(self, target_ret, iters=5000):
        """
        Optimize the portfolio weights to minimize volatility for a given target return using Gradient Descent with a Penalty Term (Lagrange Multiplier style).

        Cost Function = Variance + Lambda * (Current_Return - Target)^2

        Where: Lambda is a penalty factor to enforce the return constraint.
        """

        num_assets = len(self.FinMath.asset_names)
        weights = np.array([1.0 / num_assets] * num_assets)

        # Hyperparameters for this specific task
        learning_rate = 0.05
        penalty_factor = 100 # Lambda

        for iter in range(iters):
            ret = self.FinMath.get_portfolio_return(weights)
            var = self.FinMath.get_portfolio_variance(weights)

            # 2. Calculate Gradients (Analytical is messy, we use Finite Diff again for consistency)
            # Derivative of Variance w.r.t weights + Derivative of Penalty
            gradients = np.zeros_like(weights)
            current_cost = var + penalty_factor * (ret - target_ret) ** 2

            h = 1e-5
            for i in range(num_assets):
                weights_n = weights.copy()
                weights_n[i] += h

                # Nudged Cost
                ret_n = self.FinMath.get_portfolio_return(weights_n)
                var_n = self.FinMath.get_portfolio_variance(weights_n)
                cost_n = var_n + penalty_factor * (ret_n - target_ret) ** 2

                gradients[i] = (cost_n - current_cost) / h
            
            # 3. Gradient Descent (We want to MINIMIZE Cost)
            weights = weights - (learning_rate * gradients)
            
            # 4. Constraints (Positivity & Sum to 1)
            weights[weights < 0] = 0
            weights = weights / np.sum(weights)
        
        return weights
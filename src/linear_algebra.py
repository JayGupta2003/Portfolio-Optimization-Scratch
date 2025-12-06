import numpy as np

class FinancialMath:
    def __init__(self, prices_df):
        """
        Initializes with a DataFrame of prices.
        Converts everything to Numpy matrices.
        """
        # Calculate daily returns: (Price_t / Price_t-1) - 1
        self.returns = prices_df.pct_change().dropna()

        # Convert to pure Numpy Matrix (T x N)
        # T = Time periods, N = Number of Assets
        self.returns_matrix = self.returns.values
        self.asset_names = self.returns.columns.tolist()

    def get_mean_returns(self):
        """
        Calculates average daily return for each asset.
        Math: Sum of column / count
        """
        return np.mean(self.returns_matrix, axis=0)
    
    def get_covariance_matrix(self):
        """
        Calculates the Covariance Matrix (Sigma) from scratch.
        
        Math:
        Cov(X, Y) = E[(X - mean_x)(Y - mean_y)]
        
        Matrix Form:
        Sigma = (1 / (T - 1)) * (R - mu)^T . (R - mu)
        
        Where:
        R  = Returns Matrix
        mu = Mean Returns Vector
        T  = Number of time periods
        """
        # 1. Calculate Mean of each asset (mu)
        mu = self.get_mean_returns()

        # 2. Center the data (Subtract mean from each return)
        #Broadcasting: (T x N) - (1 x N)
        centered_returns = self.returns_matrix - mu

        # 3. Calculate Sample Size (T - 1)
        T = centered_returns.shape[0]

        # 4. Matrix Multiplication: Transpose . Centered
        # (N x T) . (T x N) = (N x N) Matrix
        # This effectively sums the products of deviations for every pair
        covariance_matrix = np.dot(centered_returns.T, centered_returns) / (T - 1)

        return covariance_matrix
    
    def get_portfolio_variance(self, weights):
        """
        Calculates Portfolio Risk (Variance) using Linear Algebra.
        
        Math: Portfolio Variance = w^T . Sigma . w
        
        Where:
        w = Weights Vector
        Sigma = Covariance Matrix

        Steps:
        1. (N x N) * (N x 1) -> (N x 1) Intermediate Vector
        2. (1 x N) * (N x 1) -> Scalar (The Variance)
        """
        # Ensure weights is a Numpy array
        w = np.array(weights)

        # Get Covariance Matrix
        sigma = self.get_covariance_matrix()

        # 1. Intermediate Vector: Sigma . w
        temp = np.dot(sigma, w)

        # 2. Final Variance: w^T . temp
        portfolio_variance = np.dot(w.T, temp)

        return portfolio_variance
    
    def get_portfolio_return(self, weights):
        """
        Calculates expected Portfolio Return.
        
        Math: Portfolio Return = w . mu
        
        Where:
        w = Weights Vector
        mu = Mean Returns Vector
        """
        # Ensure weights is a Numpy array
        w = np.array(weights)

        # Get Mean Returns
        mu = self.get_mean_returns()

        # Portfolio Return: w^T . mu
        daily_return = np.dot(w, mu)
        # Annualize the return (Assuming 252 trading days)
        portfolio_return = daily_return * 252

        return portfolio_return
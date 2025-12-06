import yfinance as yf
import pandas as pd

def fetch_market_data(tickers, start_date, end_date):
    """
    Downloads adjusted close prices for the Asset Pool.
    """

    print(f"Downloading data for {len(tickers)} assets from {start_date} to {end_date}...")

    data = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)['Close']

    data = data.dropna(axis=1, how='any')

    print(f"Downloaded data for {data.shape[1]} assets over {data.shape[0]} time periods.")
    
    return data
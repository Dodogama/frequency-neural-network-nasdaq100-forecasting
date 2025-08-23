import logging
import os
import pandas as pd
import dotenv
from alpha_vantage.timeseries import TimeSeries

class AlphaVantageConn:
    """
    A class to connect to the AlphaVantage API and fetch daily stock data.
    """
    def __init__(self) -> None:
        dotenv.load_dotenv()
        self.key = os.getenv('AV_KEY')
        if not self.key:
            raise ValueError("AlphaVantage API key not found. Please set AV_KEY in your .env file.")
        
    def get_daily_prices(self, ticker: str, outputsize: str = "compact") -> pd.DataFrame | None:
        """
        Executes an AlphaVantage API call to get daily stock prices for a ticker.
        
        Args:
            ticker (str): The stock symbol to query.
            outputsize (str): "compact" for last 100 points, "full" for all history.

        Returns:
            pd.DataFrame or None: A DataFrame with price data or None if an error occurs.
        """
        ts = TimeSeries(key=self.key, output_format="pandas")
        try:
            df, _ = ts.get_daily(symbol=ticker, outputsize=outputsize)
            df.rename(columns=lambda x: x.split('. ')[-1], inplace=True)
            df.index.name = 'timestamp'
            print(f"Successfully fetched {len(df)} data points for {ticker}.")
            return df.reset_index()
        
        except Exception as e:
            print(f"Could not retrieve data for {ticker}: {e}")
            return None

    def save_dataframe_to_csv(self, df: pd.DataFrame, ticker: str, output_dir: str, 
                              sfx: str="daily_prices"):
        """
        Saves a DataFrame to a CSV file in the specified output directory.
        """
        if df is None or df.empty:
            print(f"No data to save for {ticker}.")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        file_path = os.path.join(output_dir, f"{ticker}_{sfx}.csv")
        df.to_csv(file_path, index=False)
        print(f"Saved {len(df)} data points for {ticker} to {file_path}")
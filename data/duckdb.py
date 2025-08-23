# NOTE no longer considering a db solution now using DVC on raw data formats instead
import duckdb
import pandas as pd

class DuckDBManager:
    """
    A class to manage interactions with a DuckDB database.
    """
    def __init__(self, db_file: str):
        self.db_file = db_file
        self.conn = duckdb.connect(database=self.db_file, read_only=False)
        self.create_price_table()

    def create_price_table(self):
        """Creates the daily_prices table if it doesn't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_prices (
                timestamp TIMESTAMP,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                adjusted_close DOUBLE,
                volume BIGINT,
                ticker VARCHAR,
                PRIMARY KEY (ticker, timestamp)
            );
        """)
        print("Database table 'daily_prices' is ready.")

    def insert_price_data(self, df: pd.DataFrame, ticker: str):
        """Inserts a DataFrame of price data into the database."""
        if df is None or df.empty:
            return
        
        # Add the ticker symbol to each row
        df['ticker'] = ticker
        
        # Match df columns to schema
        # df = ...
        
        self.conn.execute(f"""
            INSERT INTO daily_prices
            SELECT * FROM df
            ON CONFLICT (ticker, timestamp) DO NOTHING;
        """)
        print(f"Inserted or updated data for {ticker} in the database.")
        
    def close(self):
        """Closes the database connection."""
        self.conn.close()
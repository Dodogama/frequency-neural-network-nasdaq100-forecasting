import os
import sys
import time
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)

from data.alphavantage import AlphaVantageConn

def parse_arguments():
    """
    Parses command-line arguments for the data ingestion script.
    """
    parser = argparse.ArgumentParser(description="Fetch daily stock prices from AlphaVantage as CSV.")
    # Argument for the input file containing tickers
    parser.add_argument("--ticker-file", type=str, default="./data/nasdaq100.txt", help="Path to the text file containing the list of stock tickers.")
    parser.add_argument("--output-dir", type=str, default="./data/raw", help="Directory where the raw CSV data for each ticker will be saved.")
    parser.add_argument("--processed-file", type=str, default="./data/processed_tickers.txt", help="Path to the file that tracks already processed tickers.")
    parser.add_argument("--limit", type=int, default=25, help="Maximum number of tickers to process in this run to respect API limits.")
    # Parse
    args = parser.parse_args()
    return args

def main(args):
    """
    Main function to orchestrate the data fetching and storing process
    """
    # Use arguments passed from the command line
    TICKER_PATH = args.ticker_file
    RAW_DATA_DIR = args.output_dir
    PROCESSED_TICKERS_FILE = args.processed_file
    TICKER_LIMIT = args.limit

    # Ensure the output directory for raw data exists
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    print(f"Ensured output directory '{RAW_DATA_DIR}' exists.")

    # Initialize the connection to the AlphaVantage API
    av_conn = AlphaVantageConn()
    
    # Read the list of all tickers to be processed
    all_tickers = []
    try:
        with open(TICKER_PATH, 'r') as file:
            for line in file:
                all_tickers.append(line.strip())
    except FileNotFoundError:
        print(f"Error: Ticker file not found at '{TICKER_PATH}'. Exiting.")
        return
    
    # Read the set of tickers that have already been processed
    processed_tickers_set = set()
    if os.path.exists(PROCESSED_TICKERS_FILE):
        with open(PROCESSED_TICKERS_FILE, 'r') as f:
            for line in f:
                processed_tickers_set.add(line.strip())
    
    # Determine which tickers are new and need to be processed
    unprocessed_tickers = [ticker for ticker in all_tickers if ticker not in processed_tickers_set]
    if not unprocessed_tickers:
        print("All tickers have been processed. Exiting.")
        return

    # Limit the number of tickers for this run based on the provided limit
    tickers_to_process = unprocessed_tickers[:TICKER_LIMIT]
    print(f"Starting process for {len(tickers_to_process)} tickers: {tickers_to_process}")
    print(f"Remaining tickers to process: {len(unprocessed_tickers) - len(tickers_to_process)}")
    
    # Loop through each ticker, fetch data, and save it
    newly_processed_in_this_run = []
    for ticker in tickers_to_process:
        print("-" * 50)
        try:
            # Call API
            price_df = av_conn.get_daily_prices(ticker, outputsize="full")
            # Process data if exists
            if price_df is not None and not price_df.empty:
                av_conn.save_dataframe_to_csv(price_df, ticker, RAW_DATA_DIR)
                newly_processed_in_this_run.append(ticker)
            else:
                print(f"No data returned for ticker '{ticker}'. It might be invalid or an API issue.")
            # Rate limit
            print("Waiting 15 seconds to respect API rate limit...")
            time.sleep(15)
        except Exception as e:
            print(f"An error occurred while processing ticker {ticker}: {e}")

    # Update the processed tickers file with the ones completed in current run
    if newly_processed_in_this_run:
        with open(PROCESSED_TICKERS_FILE, 'a') as f:
            for ticker in newly_processed_in_this_run:
                f.write(ticker + '\n')
        print(f"Updated '{PROCESSED_TICKERS_FILE}' with {len(newly_processed_in_this_run)} new tickers.")

    print("-" * 50)
    print(f"✅ Process complete for this run. Raw data saved to '{RAW_DATA_DIR}'.")
    print("Remember to use 'dvc add data/raw' and 'git commit' to version control your raw data.")

if __name__ == "__main__":
    cli_args = parse_arguments()
    main(cli_args)

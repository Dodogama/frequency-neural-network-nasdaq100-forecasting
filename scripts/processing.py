import os
import sys
import pandas as pd
import numpy as np
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data import indicators 

def parse_arguments():
    """
    Parses command-line arguments for the data processing script.
    """
    parser = argparse.ArgumentParser(description="Process raw stock data and apply technical indicators.")
    # Argument for the input directory containing raw CSV files
    parser.add_argument("--input-dir", type=str, default="./data/raw", help="Directory containing the raw daily price CSV files.")
    parser.add_argument("--output-dir", type=str, default="./data/processed", help="Directory where the processed data with indicators will be saved.")
    # Parse
    args = parser.parse_args()
    return args

def apply_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies a suite of technical indicators to a given DataFrame.
    The DataFrame is expected to have 'open', 'high', 'low', 'close', and 'volume' columns.
    """
    # Ensure data is sorted by timestamp before applying indicators
    df = df.sort_values(by='timestamp').copy()

    # Extract columns as NumPy arrays for performance
    high = df['high'].to_numpy()
    low = df['low'].to_numpy()
    close = df['close'].to_numpy()
    volume = df['volume'].to_numpy()

    # Trend Indicators
    df['ema_10'] = indicators.ema(close, alpha=2/(10+1))
    df['sma_10'] = indicators.sma(close, window=10)
    df['bb_upper_20_2'], df['bb_lower_20_2'] = indicators.bbands(close, window=20, num_std=2)
    df['true_range'] = indicators.true_range(high, low, close)
    df['adx_14'] = indicators.adx(high, low, close, window=14)
    df['aroon_up_25'], df['aroon_down_25'] = indicators.aroon(high, low, window=25)

    # Momentum Indicators
    df['rsi_14'] = indicators.rsi(close, window=14)
    df['stoch_k_14_3'], df['stoch_d_14_3'] = indicators.stoch(high, low, close, window=14, smooth_window=3)
    df['macd'], df['macd_signal'], df['macd_hist'] = indicators.macd(close)

    # Oscillator Indicators
    df['cci_20'] = indicators.cci(high, low, close, window=20)

    # Volume Indicators
    # df['obv'] = indicators.obv(close, volume)
    # df['vwap'] = indicators.vwap(high, low, close, volume)
    # df['ad'] = indicators.ad(high, low, close, volume)
    return df

def main(args):
    """
    Main function to orchestrate the data processing workflow.
    """
    RAW_DATA_DIR = args.input_dir
    PROCESSED_DATA_DIR = args.output_dir

    # Ensure the output directory exists
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    print(f"Ensured output directory '{PROCESSED_DATA_DIR}' exists.")

    # Get a list of all raw CSV files to be processed
    try:
        raw_files = [f for f in os.listdir(RAW_DATA_DIR) if f.endswith('.csv')]
    except FileNotFoundError:
        print(f"Error: Input directory '{RAW_DATA_DIR}' not found. Please check the path.")
        return
    if not raw_files:
        print(f"No raw CSV files found in '{RAW_DATA_DIR}'. Please run the ingestion script first.")
        return
    print(f"Found {len(raw_files)} raw files to process.")

    # Process each raw data file
    for filename in raw_files:
        ticker = filename.replace('_daily_prices.csv', '')
        raw_filepath = os.path.join(RAW_DATA_DIR, filename)
        processed_filepath_csv = os.path.join(PROCESSED_DATA_DIR, f"{ticker}_daily_indicators.csv")
        # Attempt to process data file
        try:
            print(f"Processing {ticker} from '{raw_filepath}'...")
            df = pd.read_csv(raw_filepath, parse_dates=['timestamp'])
            processed_df = apply_all_indicators(df)
            processed_df.to_csv(processed_filepath_csv, index=False)
            print(f"Saved processed data for {ticker} to '{processed_filepath_csv}'")
        except Exception as e:
            print(f"An error occurred while processing {ticker}: {e}")
            continue

    print("-" * 50)
    print(f"✅ Data processing complete. Processed data saved to '{PROCESSED_DATA_DIR}'.")
    print("Now, use 'dvc add data/processed' and 'git commit' to version control your processed data.")


if __name__ == "__main__":
    cli_args = parse_arguments()
    main(cli_args)

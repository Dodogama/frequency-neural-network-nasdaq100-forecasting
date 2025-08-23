import pandas as pd
import os
import sys
from functools import reduce

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    

def merge_stock_data(directory_path, output_filename="merged_stock_prices.csv", min_length=1, reference_ticker='AAPL'):
    """
    Merges multiple stock data CSVs using a reference stock for the date index.

    This function first loads a specified reference stock (e.g., AAPL). It then
    performs an inner join with other stock CSVs, but only includes those that
    have the same last 'min_length' timestamps as the reference stock.

    Args:
        directory_path (str): The path to the directory containing the CSV files.
        output_filename (str): The name of the output file to be created.
        min_length (int, optional): The minimum number of rows a CSV must have
                                    and the number of recent timestamps to validate
                                    against the reference stock. Defaults to 1.
        reference_ticker (str, optional): The ticker symbol of the stock to use
                                          as the date index reference. Defaults to 'AAPL'.
    """
    try:
        all_files = [f for f in os.listdir(directory_path) if f.endswith('.csv')]
        if not all_files:
            print(f"Error: No CSV files found in the directory '{directory_path}'.")
            return
    except FileNotFoundError:
        print(f"Error: The directory '{directory_path}' was not found.")
        return

    # Load and Validate the Reference Stock
    reference_df = None
    reference_filename = None
    for f in all_files:
        if f.upper().startswith(reference_ticker.upper() + '_'):
            reference_filename = f
            break
    if not reference_filename:
        print(f"Error: Reference stock file for ticker '{reference_ticker}' not found. Aborting.")
        return

    # Prepare universal time stamp
    try:
        print(f"Using '{reference_filename}' as the reference for the date index.")
        file_path = os.path.join(directory_path, reference_filename)
        reference_df = pd.read_csv(file_path)
        if len(reference_df) < min_length:
            print(f"Error: Reference stock '{reference_ticker}' has {len(reference_df)} rows, which is less than the required minimum of {min_length}.")
            return
        reference_df = reference_df[['timestamp', 'close']].rename(columns={'close': reference_ticker})
        reference_df.set_index('timestamp', inplace=True)
        reference_validation_stamps = reference_df.index[-min_length:]
    except Exception as e:
        print(f"An error occurred while processing reference file {reference_filename}: {e}")
        return

    # Verify valid tickers to join
    print(f"Found {len(all_files)} total CSV files. Validating against reference...")
    list_of_dataframes = []
    for filename in all_files:
        if filename == reference_filename:
            continue
        try:
            ticker = os.path.splitext(filename)[0].split('_')[0]
            if not ticker:
                print(f"Warning: Could not extract ticker from '{filename}'. Skipping.")
                continue

            file_path = os.path.join(directory_path, filename)
            df = pd.read_csv(file_path)

            if len(df) < min_length:
                print(f"Info: Skipping '{filename}' because it has {len(df)} rows, less than the minimum of {min_length}.")
                continue

            if 'timestamp' not in df.columns or 'close' not in df.columns:
                print(f"Warning: Skipping '{filename}' because it's missing 'timestamp' or 'close' columns.")
                continue

            # Enforce min length context before joining
            current_validation_stamps = pd.Index(df['timestamp'].tail(min_length))
            if not current_validation_stamps.equals(reference_validation_stamps):
                print(f"Info: Skipping '{filename}'. Its recent timestamps do not align with the reference stock.")
                continue

            # Process and add the valid dataframe
            df = df[['timestamp', 'close']].rename(columns={'close': ticker})
            df.set_index('timestamp', inplace=True)
            list_of_dataframes.append(df)

        except Exception as e:
            print(f"An error occurred while processing {filename}: {e}")

    # Stitch data onto reference ticker
    print(f"Joining {len(list_of_dataframes)} valid stocks to the '{reference_ticker}' reference...")
    merged_df = reference_df.join(list_of_dataframes, how='inner')
    merged_df.to_csv(output_filename)
    final_tickers_count = merged_df.shape[1]
    print(f"\n✅ Success! Merged {final_tickers_count} files into '{output_filename}'.")
    print(f"The final dataset has {merged_df.shape[0]} rows and {final_tickers_count} columns (tickers).")


if __name__ == "__main__":
    input_path = './data/raw/'
    destination_path = './data/inputs/nasdaq100_close.csv'

    if not os.path.exists(input_path):
        print(f"The directory '{input_path}' does not exist.")
        print("Please create it, add your CSV files, and run the script again.")
    else:
        merge_stock_data(input_path, destination_path)


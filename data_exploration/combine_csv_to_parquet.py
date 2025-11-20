import pandas as pd
import os
import glob

# Create data folder if it doesn't exist
os.makedirs('data', exist_ok=True)

# Define the base path to the klines directory
base_path = 'binance_data/data/spot/monthly/klines'

# Define the column names
columns = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore"
]

# Get list of coin directories
coin_dirs = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]

for coin in coin_dirs:
    coin_path = os.path.join(base_path, coin)
    # Assuming each coin has a '5m' subdirectory
    interval_path = os.path.join(coin_path, '5m')
    if not os.path.exists(interval_path):
        continue

    # Get all CSV files in the interval directory
    csv_files = glob.glob(os.path.join(interval_path, '*.csv'))

    if not csv_files:
        continue

    # Read and concatenate all CSV files
    dfs = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file, header=None)
        filename = os.path.basename(csv_file)
        year = int(filename.split('-')[2])
        unit = 'us' if year >= 2025 else 'ms'
        df[0] = pd.to_datetime(df[0], unit=unit, utc=True)
        df[6] = pd.to_datetime(df[6], unit=unit, utc=True)
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=True)
    
    # Set column names
    combined_df.columns = columns

    # Sort by open_time
    combined_df = combined_df.sort_values('open_time').reset_index(drop=True)

    # Remove ignore column
    combined_df = combined_df.drop(columns=['ignore'])

    # Export to Parquet in data folder
    output_file = os.path.join('data', f'{coin}.parquet')
    combined_df.to_parquet(output_file, index=False)

    print(f'Exported {coin} to {output_file}')
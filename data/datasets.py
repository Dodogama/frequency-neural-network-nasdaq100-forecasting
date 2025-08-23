import torch
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler

class TickerForecastingDataset(Dataset):
    """
    PyTorch Dataset for time-series forecasting with normalization
    """
    def __init__(
        self, 
        csv_file: str, 
        flag: str='train', 
        lookback_window: int=10, 
        forecast_horizon: int=1, 
        train_ratio: float=0.7, 
        val_ratio: float=0.15
    ):
        """
        Args:
            csv_file (string): Path to the csv file with time-series data.
            flag (string): One of 'train', 'val', or 'test' to determine which dataset split to use.
            lookback_window (int): The number of previous time steps to use as input features.
            forecast_horizon (int): The number of future time steps to predict.
            train_ratio (float): The proportion of data to use for training.
            val_ratio (float): The proportion of data to use for validation. The rest is for testing.
        """
        assert flag in ['train', 'test', 'val']
        self.flag = flag
        self.lookback_window = lookback_window
        self.forecast_horizon = forecast_horizon

        # Load
        df = pd.read_csv(csv_file)
        self.tickers = df.columns[1:].tolist()
        self.num_tickers = len(self.tickers)
        price_data = df[self.tickers].values.astype('float32')

        # Calculate split points
        n_samples = len(price_data)
        train_end = int(n_samples * train_ratio)
        val_end = int(n_samples * (train_ratio + val_ratio))

        # Normalize (train only fit)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        train_data_for_scaling = price_data[:train_end]
        self.scaler.fit(train_data_for_scaling)
        scaled_data = self.scaler.transform(price_data)

        # Assign splits
        if self.flag == 'train':
            self.data = scaled_data[:train_end]
        elif self.flag == 'val':
            self.data = scaled_data[train_end:val_end]
        else:
            self.data = scaled_data[val_end:]
            
    def __len__(self):
        """
        Returns the total number of samples that can be generated from the split.
        """
        return len(self.data) - self.lookback_window - self.forecast_horizon + 1

    def __getitem__(self, index):
        """
        Retrieves a sample from the dataset at the given index on-the-fly.
        """
        # Define the start and end of the input sequence
        seq_start = index
        seq_end = index + self.lookback_window
        # Define the end of the target sequence
        target_end = seq_end + self.forecast_horizon

        # Extract input and target sequences
        input_sequence = self.data[seq_start:seq_end]
        target_sequence = self.data[seq_end:target_end]

        # Convert to PyTorch tensors
        features = torch.tensor(input_sequence, dtype=torch.float32)
        target = torch.tensor(target_sequence, dtype=torch.float32)
        
        return features, target

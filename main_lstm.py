import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import time
import os
import numpy as np
import wandb

from data.datasets import TickerForecastingDataset
from models.seq2seq import Seq2Seq, Encoder, Decoder
from utils.utils import save_model, load_model, evaluate

def get_args():
    """
    Parses command-line arguments for the training script.
    """
    parser = argparse.ArgumentParser(description='Seq2Seq LSTM for Ticker Forecasting')
    # Data arguments
    parser.add_argument('--csv_file', type=str, default='./data/inputs/nasdaq100_close.csv', help='path to the csv file')
    parser.add_argument('--lookback_window', type=int, default=30, help='input sequence length')
    parser.add_argument('--forecast_horizon', type=int, default=7, help='prediction sequence length')
    parser.add_argument('--train_ratio', type=float, default=0.7)
    parser.add_argument('--val_ratio', type=float, default=0.15)
    # Model arguments
    parser.add_argument('--hidden_dim', type=int, default=128, help='hidden dimensions for LSTM')
    parser.add_argument('--num_layers', type=int, default=2, help='number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout rate')
    # Training arguments
    parser.add_argument('--train_epochs', type=int, default=50, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='input data batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='optimizer learning rate')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    parser.add_argument('--output_dir', type=str, default='output/tickers_lstm', help='directory to save model checkpoints')
    # Wandb arguments
    parser.add_argument('--wandb_project', type=str, default='frequency-neural-networks-nasdaq100-forecasting', help='wandb project name')
    parser.add_argument('--wandb_entity', type=str, default='conradli90-duke-university', help='wandb entity name')
    parser.add_argument('--wandb_run_name', type=str, default=None, help='wandb run name')
    # Parse
    args = parser.parse_args()
    print(f'Training configs: {args}')
    return args

def train(model, train_dataloader, val_dataloader, optimizer, criterion, args, device):
    """
    Main training loop for the Seq2Seq model. Tracks best model and logs to wandb.
    """
    result_train_file = os.path.join(args.output_dir, 'train')
    best_model_path = os.path.join(result_train_file, 'best_model.pth')
    best_val_loss = float('inf')

    print("Starting training...")
    for epoch in range(args.train_epochs):
        epoch_start_time = time.time()
        model.train()
        train_loss_total = 0
        
        for i, (x, y) in enumerate(train_dataloader):
            x, y = x.float().to(device), y.float().to(device)
            
            optimizer.zero_grad()
            
            forecast = model(x, y.shape[1])
            
            loss = criterion(forecast, y)
            loss.backward()
            optimizer.step()
            
            train_loss_total += float(loss)

        train_loss = train_loss_total / len(train_dataloader)
        val_loss = validate(model, val_dataloader, criterion, device)
        
        print(f'| end of epoch {epoch+1:3d} | time: {time.time() - epoch_start_time:5.2f}s | train_loss {train_loss:5.4f} | val_loss {val_loss:5.4f}')
        
        # Log metrics to wandb
        wandb.log({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss
        })

        # Save the best model and log it as an artifact
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f'New best model saved to {best_model_path}')

            # Create a wandb artifact
            artifact = wandb.Artifact(
                name=f'{wandb.run.name}-best-model', 
                type='model',
                description='The best performing LSTM model based on validation loss.'
            )
            # Add the saved model file to the artifact
            artifact.add_file(best_model_path)
            # Log the artifact to the wandb run
            wandb.log_artifact(artifact)
            print(f'New best model saved as a wandb artifact.')

    print("Training finished.")
    return best_model_path


def validate(model, vali_loader, criterion, device):
    """
    Performs validation on the model.
    """
    model.eval()
    loss_total = 0
    preds = []
    trues = []
    with torch.no_grad():
        for i, (x, y) in enumerate(vali_loader):
            x, y = x.float().to(device), y.float().to(device)
            
            forecast = model(x, y.shape[1])
            loss = criterion(forecast, y)
            loss_total += float(loss)
            
            preds.append(forecast.detach().cpu().numpy())
            trues.append(y.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)

    score = evaluate(trues, preds)
    print(f'Validation Score: MAPE {score[0]:7.4%}; MAE {score[1]:7.4f}; RMSE {score[2]:7.4f}.')
    model.train()
    return loss_total / len(vali_loader)

def test(model, test_loader, criterion, device, best_model_path):
    """
    Evaluates the best model on the test set.
    """
    print("\nStarting testing...")
    try:
        model.load_state_dict(torch.load(best_model_path))
        print("Best model loaded for testing.")
    except FileNotFoundError:
        print(f"Error: Could not find best model at {best_model_path}. Testing with the last model state.")

    model.eval()
    loss_total = 0
    preds = []
    trues = []
    with torch.no_grad():
        for i, (x, y) in enumerate(test_loader):
            x, y = x.float().to(device), y.float().to(device)
            
            forecast = model(x, y.shape[1])
            loss = criterion(forecast, y)
            loss_total += float(loss)
            
            preds.append(forecast.detach().cpu().numpy())
            trues.append(y.detach().cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    
    score = evaluate(trues, preds)
    print(f'---> Test Score: MAPE {score[0]:7.4%}; MAE {score[1]:7.4f}; RMSE {score[2]:7.4f}.')

    # Log test metrics to wandb
    wandb.log({
        'test_mape': score[0],
        'test_mae': score[1],
        'test_rmse': score[2]
    })
    print("Testing finished.")


def main():
    """
    Main function to run the entire pipeline.
    """
    args = get_args()

    # Init wandb
    wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=args, name=args.wandb_run_name)

    # Create output dir
    result_train_file = os.path.join(args.output_dir, 'train')
    if not os.path.exists(result_train_file):
        os.makedirs(result_train_file)

    # Init datasets/loaders
    print("Loading data...")
    train_set = TickerForecastingDataset(
        csv_file=args.csv_file, flag='train', lookback_window=args.lookback_window,
        forecast_horizon=args.forecast_horizon, train_ratio=args.train_ratio, val_ratio=args.val_ratio
    )
    val_set = TickerForecastingDataset(
        csv_file=args.csv_file, flag='val', lookback_window=args.lookback_window,
        forecast_horizon=args.forecast_horizon, train_ratio=args.train_ratio, val_ratio=args.val_ratio
    )
    test_set = TickerForecastingDataset(
        csv_file=args.csv_file, flag='test', lookback_window=args.lookback_window,
        forecast_horizon=args.forecast_horizon, train_ratio=args.train_ratio, val_ratio=args.val_ratio
    )

    train_dataloader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_dataloader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)
    test_dataloader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0, drop_last=False)

    # Define model based on args
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    input_dim = train_set.num_tickers
    output_dim = train_set.num_tickers

    encoder = Encoder(input_dim, args.hidden_dim, args.num_layers, args.dropout)
    decoder = Decoder(output_dim, args.hidden_dim, args.num_layers, args.dropout)
    model = Seq2Seq(encoder, decoder, device).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss(reduction='mean').to(device)
    
    # Train
    best_model_path = train(model, train_dataloader, val_dataloader, optimizer, criterion, args, device)

    # Test
    test(model, test_dataloader, criterion, device, best_model_path)

    wandb.finish()


if __name__ == '__main__':
    main()

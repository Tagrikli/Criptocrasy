import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score, confusion_matrix, classification_report
import os
import pickle
from config import *
from dataset.preprocess import preprocess_data
from dataset.dataset import TimeSeriesWindowDataset
from models.transformer import INJTransformer
from utils.metrics import directional_accuracy_reg, directional_accuracy_cls, get_confusion_matrix, get_classification_report


def load_model_checkpoint(model_path, device):
    """Load the best model checkpoint."""
    model = INJTransformer(feature_dim=len(FEATURE_COLUMNS)).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def run_inference(model, test_loader, device):
    """Run inference on test set and collect predictions and targets."""
    all_reg_preds = []
    all_cls_preds = []
    all_reg_targets = []
    all_cls_targets = []

    with torch.no_grad():
        for x, y_reg, y_cls in test_loader:
            x = x.to(device)
            y_reg = y_reg.to(device)
            y_cls = y_cls.to(device)

            reg_pred, cls_logits = model(x)

            all_reg_preds.append(reg_pred.cpu().numpy())
            all_cls_preds.append(cls_logits.cpu().numpy())
            all_reg_targets.append(y_reg.cpu().numpy())
            all_cls_targets.append(y_cls.cpu().numpy())

    return np.concatenate(all_reg_preds), np.concatenate(all_cls_preds), np.concatenate(all_reg_targets), np.concatenate(all_cls_targets)


def compute_metrics(reg_preds, cls_preds, reg_targets, cls_targets):
    """Compute all required metrics."""
    # Regression metrics
    mse_val = mean_squared_error(reg_targets, reg_preds)
    mae_val = mean_absolute_error(reg_targets, reg_preds)

    # Directional metrics
    dir_acc_reg = directional_accuracy_reg(reg_targets, reg_preds)
    dir_acc_cls = directional_accuracy_cls(cls_targets, cls_preds)

    # Confusion matrix and classification report
    conf_matrix = get_confusion_matrix(cls_targets, cls_preds)
    cls_report = get_classification_report(cls_targets, cls_preds)

    return {
        'mse': mse_val,
        'mae': mae_val,
        'directional_accuracy_regression': dir_acc_reg,
        'directional_accuracy_classification': dir_acc_cls,
        'confusion_matrix': conf_matrix,
        'classification_report': cls_report
    }


def backtest_returns(reg_targets, cls_preds, cls_targets=None):
    """Simple backtest: go long when predicted class is 'up' (2), else flat."""
    # Predicted positions: 1 if up, 0 otherwise
    pred_positions = (np.argmax(cls_preds, axis=1) == 2).astype(int)

    # Actual returns (log returns from target)
    log_returns = reg_targets

    # Strategy returns: position * log_return
    strategy_log_returns = pred_positions * log_returns

    # Cumulative return (correctly handle log returns by summing then exponentiating)
    cum_return = np.exp(np.sum(strategy_log_returns)) - 1

    # Sharpe ratio (annualized, assuming 5min data: 288 periods per day, 252 trading days)
    # Daily returns from 5min - correctly aggregate log returns
    daily_returns = []
    for i in range(0, len(strategy_log_returns), 288):  # 288 * 5min = 24 hours
        daily_log_ret = np.sum(strategy_log_returns[i:i+288])
        daily_ret = np.exp(daily_log_ret) - 1
        daily_returns.append(daily_ret)

    daily_returns = np.array(daily_returns)
    if len(daily_returns) > 1:
        mean_daily = np.mean(daily_returns)
        std_daily = np.std(daily_returns)
        sharpe_ratio = (mean_daily / std_daily) * np.sqrt(252) if std_daily > 0 else 0
    else:
        sharpe_ratio = 0

    return {
        'cumulative_return': cum_return,
        'sharpe_ratio': sharpe_ratio,
        'total_trades': np.sum(pred_positions),
        'win_rate': np.mean(strategy_log_returns > 0) if np.sum(pred_positions) > 0 else 0
    }


def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model_path = os.path.join(CHECKPOINTS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at {model_path}")
    model = load_model_checkpoint(model_path, device)
    print("Loaded model checkpoint")

    # Preprocess data (get test set)
    print("Preprocessing data...")
    _, _, df_test, scaler = preprocess_data()

    # Create test dataset and loader
    test_dataset = TimeSeriesWindowDataset(
        df_test, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label"
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(f"Test dataset size: {len(test_dataset)}")

    # Run inference
    print("Running inference...")
    reg_preds, cls_preds, reg_targets, cls_targets = run_inference(model, test_loader, device)

    # Compute metrics
    print("Computing metrics...")
    metrics = compute_metrics(reg_preds, cls_preds, reg_targets, cls_targets)

    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"MSE: {metrics['mse']:.6f}")
    print(f"MAE: {metrics['mae']:.6f}")
    print(f"Directional Accuracy (Regression): {metrics['directional_accuracy_regression']:.4f}")
    print(f"Directional Accuracy (Classification): {metrics['directional_accuracy_classification']:.4f}")

    print("\nConfusion Matrix:")
    print(metrics['confusion_matrix'])

    print("\nClassification Report:")
    print(metrics['classification_report'])

    # Backtest
    print("\n" + "="*30)
    print("BACKTEST RESULTS")
    print("="*30)
    backtest_results = backtest_returns(reg_targets, cls_preds)
    print(f"Cumulative Return: {backtest_results['cumulative_return']:.4f}")
    print(f"Sharpe Ratio: {backtest_results['sharpe_ratio']:.4f}")
    print(f"Total Trades: {backtest_results['total_trades']}")
    print(f"Win Rate: {backtest_results['win_rate']:.4f}")

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import random
import numpy as np
import wandb
from config import *
from dataset.preprocess import preprocess_data
from dataset.dataset import TimeSeriesWindowDataset
from models.transformer import INJTransformer
from utils.losses import JointLoss
from utils.early_stopping import EarlyStopping
from utils.logging import setup_tensorboard

# Training hyperparameters
BATCH_SIZE = 512
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LOG_EVERY_N_STEPS = 100
PATIENCE = 10
GRADIENT_CLIP_NORM = 1.0
RANDOM_SEED = 42

def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior (may impact performance)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def create_dataloaders(df_train, df_val, df_test):
    train_dataset = TimeSeriesWindowDataset(
        df_train, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label"
    )
    val_dataset = TimeSeriesWindowDataset(
        df_val, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label"
    )
    test_dataset = TimeSeriesWindowDataset(
        df_test, FEATURE_COLUMNS, SEQ_LEN, "log_ret_future", "direction_label"
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, val_loader, test_loader

def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_reg_loss = 0.0
    total_cls_loss = 0.0
    total_acc = 0.0
    num_batches = 0

    with torch.no_grad():
        for x, y_reg, y_cls in val_loader:
            x = x.to(device)
            y_reg = y_reg.to(device)
            y_cls = y_cls.to(device)

            reg_pred, cls_pred = model(x)
            loss, reg_loss, cls_loss = criterion(reg_pred, y_reg, cls_pred, y_cls)

            preds = torch.argmax(cls_pred, dim=1)
            acc = (preds == y_cls).float().mean()

            total_loss += loss.item()
            total_reg_loss += reg_loss.item()
            total_cls_loss += cls_loss.item()
            total_acc += acc.item()
            num_batches += 1

    avg_loss = total_loss / num_batches
    avg_reg_loss = total_reg_loss / num_batches
    avg_cls_loss = total_cls_loss / num_batches
    avg_acc = total_acc / num_batches

    return avg_loss, avg_reg_loss, avg_cls_loss, avg_acc

def save_checkpoint(model, optimizer, scheduler, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }, path)

def main():
    # Set random seeds for reproducibility
    set_seed(RANDOM_SEED)
    print(f"Random seed set to: {RANDOM_SEED}")

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize wandb with proper configuration
    wandb.init(
        project="inj_transformer",
        config={
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY,
            "seq_len": SEQ_LEN,
            "horizon": HORIZON,
            "patience": PATIENCE,
            "gradient_clip_norm": GRADIENT_CLIP_NORM,
            "random_seed": RANDOM_SEED,
        },
        mode="online"  # Change to "disabled" to turn off wandb
    )

    # Preprocess data
    print("Preprocessing data...")
    df_train, df_val, df_test, scaler = preprocess_data()

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(df_train, df_val, df_test)

    # Initialize model
    model = INJTransformer(feature_dim=len(FEATURE_COLUMNS)).to(device)

    # Initialize loss, optimizer, scheduler
    criterion = JointLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=PATIENCE)

    # Initialize TensorBoard writer
    writer = setup_tensorboard(os.path.join(ARTIFACTS_DIR, "tensorboard"))

    # Training loop
    best_val_loss = float('inf')
    global_step = 0

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_reg_loss = 0.0
        epoch_cls_loss = 0.0
        num_batches = 0

        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}") as pbar:
            for batch_idx, (x, y_reg, y_cls) in enumerate(pbar):
                x = x.to(device)
                y_reg = y_reg.to(device)
                y_cls = y_cls.to(device)

                optimizer.zero_grad()

                reg_pred, cls_pred = model(x)
                loss, reg_loss, cls_loss = criterion(reg_pred, y_reg, cls_pred, y_cls)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()

                epoch_loss += loss.item()
                epoch_reg_loss += reg_loss.item()
                epoch_cls_loss += cls_loss.item()
                num_batches += 1
                global_step += 1

                # Log every N steps
                if global_step % LOG_EVERY_N_STEPS == 0:
                    writer.add_scalar('train/loss', loss.item(), global_step)
                    writer.add_scalar('train/reg_loss', reg_loss.item(), global_step)
                    writer.add_scalar('train/cls_loss', cls_loss.item(), global_step)

                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'reg_loss': f"{reg_loss.item():.4f}",
                    'cls_loss': f"{cls_loss.item():.4f}"
                })

        avg_train_loss = epoch_loss / num_batches
        avg_train_reg_loss = epoch_reg_loss / num_batches
        avg_train_cls_loss = epoch_cls_loss / num_batches

        # Validation
        val_loss, val_reg_loss, val_cls_loss, val_acc = validate(model, val_loader, criterion, device)

        # Log to TensorBoard
        writer.add_scalar('epoch/train_loss', avg_train_loss, epoch)
        writer.add_scalar('epoch/train_reg_loss', avg_train_reg_loss, epoch)
        writer.add_scalar('epoch/train_cls_loss', avg_train_cls_loss, epoch)
        writer.add_scalar('epoch/val_loss', val_loss, epoch)
        writer.add_scalar('epoch/val_reg_loss', val_reg_loss, epoch)
        writer.add_scalar('epoch/val_cls_loss', val_cls_loss, epoch)

        # Log to wandb
        wandb.log({
            "train_loss": avg_train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Scheduler step
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(CHECKPOINTS_DIR, "best_model.pth"))
            print(f"Saved best model with val_loss: {val_loss:.4f}")

        # Checkpointing
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(CHECKPOINTS_DIR, f"checkpoint_epoch_{epoch+1}.pth")
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, checkpoint_path)

        # Early stopping
        if early_stopping(val_loss):
            print("Early stopping triggered")
            break

    writer.close()
    wandb.finish()
    print("Training completed")

if __name__ == "__main__":
    main()
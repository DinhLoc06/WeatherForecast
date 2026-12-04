
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from model import WeatherLSTM


# ==================================
# CONFIGURATION
# ==================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA không khả dụng! Không thể huấn luyện bằng GPU.")

DEVICE = torch.device("cuda")

print("Device:", DEVICE)
print("GPU:", torch.cuda.get_device_name(0))

BATCH_SIZE = 32
EPOCHS = 80
LEARNING_RATE = 0.001
PATIENCE = 12

INPUT_SIZE = 8
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 4
HORIZON = 7

MODEL_PATH = MODEL_DIR / "weather_lstm.pth"


# ==================================
# REPRODUCIBILITY
# ==================================

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# ==================================
# LOAD DATA
# ==================================

def load_tensor(name):

    path = DATA_DIR / f"{name}.pt"

    return torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )


def prepare_data():

    X_train = load_tensor("X_train")
    Y_train = load_tensor("Y_train")

    X_val = load_tensor("X_val")
    Y_val = load_tensor("Y_val")

    train_dataset = TensorDataset(
        X_train,
        Y_train,
    )

    val_dataset = TensorDataset(
        X_val,
        Y_val,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=DEVICE.type == "cuda",
    )

    return train_loader, val_loader


# ==================================
# TRAIN ONE EPOCH
# ==================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0.0

    for X_batch, Y_batch in loader:

        X_batch = X_batch.to(DEVICE, non_blocking=True)
        Y_batch = Y_batch.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        predictions = model(X_batch)

        loss = criterion(predictions, Y_batch)

        loss.backward()

        # Giới hạn gradient để ổn định quá trình huấn luyện
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)


# ==================================
# VALIDATION
# ==================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for X_batch, Y_batch in loader:

            X_batch = X_batch.to(DEVICE, non_blocking=True)
            Y_batch = Y_batch.to(DEVICE, non_blocking=True)

            predictions = model(X_batch)

            loss = criterion(predictions, Y_batch)

            total_loss += loss.item() * X_batch.size(0)

    return total_loss / len(loader.dataset)


# ==================================
# MAIN TRAINING
# ==================================

def main():

    print("===== TRAINING CONFIGURATION =====")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    train_loader, val_loader = prepare_data()

    model = WeatherLSTM(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=OUTPUT_SIZE,
        horizon=HORIZON,
    ).to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )

    best_val_loss = float("inf")
    patience_counter = 0

    print("\n===== START TRAINING =====")

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {current_lr:.7f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_size": INPUT_SIZE,
                    "hidden_size": HIDDEN_SIZE,
                    "num_layers": NUM_LAYERS,
                    "output_size": OUTPUT_SIZE,
                    "horizon": HORIZON,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch,
                },
                MODEL_PATH,
            )

            print("  -> Best model saved!")

        else:

            patience_counter += 1

            print(
                f"  -> No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered!")
            break

    print("\n===== TRAINING COMPLETED =====")
    print("Best validation loss:", best_val_loss)
    print("Model saved at:", MODEL_PATH)

    if DEVICE.type == "cuda":

        print(
            "Peak GPU memory:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                3,
            ),
            "GB",
        )


if __name__ == "__main__":
    main()

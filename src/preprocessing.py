
import numpy as np
import pandas as pd
import torch
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ==============================
# CONFIGURATION
# ==============================

ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT_DIR / "data" / "raw" / "weather_buon_ma_thuot.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SIZE = 30
HORIZON = 7

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

INPUT_FEATURES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
]

TARGET_FEATURES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
]


# ==============================
# LOAD DATA
# ==============================

def load_data():
    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if df[INPUT_FEATURES].isnull().any().any():
        raise ValueError("Dataset contains missing values!")

    if df["date"].duplicated().any():
        raise ValueError("Dataset contains duplicate dates!")

    return df


# ==============================
# TRANSFORM RAINFALL
# ==============================

def transform_rainfall(df):
    df = df.copy()

    if (df["precipitation_sum"] < 0).any():
        raise ValueError("Rainfall cannot be negative!")

    df["precipitation_sum"] = np.log1p(
        df["precipitation_sum"]
    )

    return df


# ==============================
# SPLIT CHRONOLOGICALLY
# ==============================

def split_data(df):
    n = len(df)

    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    print("\n===== DATA SPLIT =====")
    print(f"Train: {len(train_df)} rows")
    print(f"Validation: {len(val_df)} rows")
    print(f"Test: {len(test_df)} rows")

    print(
        f"Train: {train_df.date.min().date()} "
        f"-> {train_df.date.max().date()}"
    )
    print(
        f"Validation: {val_df.date.min().date()} "
        f"-> {val_df.date.max().date()}"
    )
    print(
        f"Test: {test_df.date.min().date()} "
        f"-> {test_df.date.max().date()}"
    )

    return train_df, val_df, test_df


# ==============================
# NORMALIZATION
# ==============================


def scale_data(train_df, val_df, test_df):

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    # Fit X scaler trên 8 features của train
    x_scaler.fit(train_df[INPUT_FEATURES])

    # Fit Y scaler trên 4 targets gốc của train
    # Lượng mưa đã được log1p trước đó
    y_scaler.fit(train_df[TARGET_FEATURES])

    def transform_x(df):
        return x_scaler.transform(
            df[INPUT_FEATURES]
        ).astype(np.float32)

    def transform_y(df):
        return y_scaler.transform(
            df[TARGET_FEATURES]
        ).astype(np.float32)

    train_x = transform_x(train_df)
    val_x = transform_x(val_df)
    test_x = transform_x(test_df)

    train_y = transform_y(train_df)
    val_y = transform_y(val_df)
    test_y = transform_y(test_df)

    return (
        train_x, val_x, test_x,
        train_y, val_y, test_y,
        x_scaler, y_scaler
    )


def create_sequences(
    data_x,
    data_y,
    start_target,
    end_target
):

    X, Y = [], []

    for target_start in range(
        start_target,
        end_target - HORIZON + 1
    ):

        x_start = target_start - WINDOW_SIZE
        x_end = target_start

        if x_start < 0:
            continue

        X.append(data_x[x_start:x_end])

        Y.append(
            data_y[
                target_start:target_start + HORIZON
            ]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32)
    )



# ==============================
# MAIN
# ==============================


def main():

    print("Loading dataset...")
    df = load_data()

    # Transform rainfall using log1p
    df = transform_rainfall(df)

    # Split dataset chronologically
    train_df, val_df, test_df = split_data(df)

    train_end = len(train_df)
    val_end = train_end + len(val_df)
    total = len(df)

    # Scale X and Y separately
    (
        train_x, val_x, test_x,
        train_y, val_y, test_y,
        x_scaler, y_scaler
    ) = scale_data(
        train_df,
        val_df,
        test_df
    )

    # Concatenate X and Y separately
    # Allows previous historical data for validation/test
    all_x = np.concatenate(
        [train_x, val_x, test_x],
        axis=0
    )

    all_y = np.concatenate(
        [train_y, val_y, test_y],
        axis=0
    )

    # Create sequences
    X_train, Y_train = create_sequences(
        all_x, all_y,
        WINDOW_SIZE,
        train_end
    )

    X_val, Y_val = create_sequences(
        all_x, all_y,
        train_end,
        val_end
    )

    X_test, Y_test = create_sequences(
        all_x, all_y,
        val_end,
        total
    )

    # Convert to PyTorch tensors
    tensors = {
        "X_train": torch.tensor(X_train),
        "Y_train": torch.tensor(Y_train),
        "X_val": torch.tensor(X_val),
        "Y_val": torch.tensor(Y_val),
        "X_test": torch.tensor(X_test),
        "Y_test": torch.tensor(Y_test),
    }

    # Save tensors
    for name, tensor in tensors.items():

        torch.save(
            tensor,
            OUTPUT_DIR / f"{name}.pt"
        )

    # Save scalers
    joblib.dump(
        x_scaler,
        MODEL_DIR / "x_scaler.pkl"
    )

    joblib.dump(
        y_scaler,
        MODEL_DIR / "y_scaler.pkl"
    )

    # Display tensor shapes
    print("\n===== TENSOR SHAPES =====")

    for name, tensor in tensors.items():
        print(f"{name}: {tuple(tensor.shape)}")

    print("\n===== PREPROCESSING COMPLETED =====")
    print(f"Saved tensors to: {OUTPUT_DIR}")
    print(f"Saved scalers to: {MODEL_DIR}")


if __name__ == "__main__":
    main()


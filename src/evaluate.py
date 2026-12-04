
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

from model import WeatherLSTM


# ==================================
# CONFIGURATION
# ==================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
RAW_FILE = ROOT_DIR / "data" / "raw" / "weather_buon_ma_thuot.csv"

REPORT_DIR = ROOT_DIR / "reports" / "evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "weather_lstm.pth"

TARGET_FEATURES = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
]

TARGET_NAMES = {
    "temperature_2m_mean": "Temperature (°C)",
    "relative_humidity_2m_mean": "Humidity (%)",
    "precipitation_sum": "Precipitation (mm)",
    "wind_speed_10m_mean": "Wind speed (km/h)",
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================
# LOAD MODEL
# ==================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model = WeatherLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        output_size=checkpoint["output_size"],
        horizon=checkpoint["horizon"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("===== MODEL INFORMATION =====")
    print("Device:", DEVICE)
    print("Best epoch:", checkpoint["epoch"])
    print("Best validation loss:", checkpoint["best_val_loss"])

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    return model, checkpoint


# ==================================
# LOAD TEST DATA
# ==================================

def load_test_data():

    X_test = torch.load(
        DATA_DIR / "X_test.pt",
        map_location="cpu",
        weights_only=True,
    )

    Y_test = torch.load(
        DATA_DIR / "Y_test.pt",
        map_location="cpu",
        weights_only=True,
    )

    x_scaler = joblib.load(MODEL_DIR / "x_scaler.pkl")
    y_scaler = joblib.load(MODEL_DIR / "y_scaler.pkl")

    print("\n===== TEST DATA =====")
    print("X_test:", tuple(X_test.shape))
    print("Y_test:", tuple(Y_test.shape))

    return X_test, Y_test, x_scaler, y_scaler


# ==================================
# PREDICTION
# ==================================

def predict(model, X_test):

    X_test = X_test.to(DEVICE)

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X_test), 32):

            batch = X_test[start:start + 32]

            output = model(batch)

            predictions.append(
                output.cpu().numpy()
            )

    return np.concatenate(predictions, axis=0)


# ==================================
# INVERSE TRANSFORM
# ==================================

def inverse_transform(data, y_scaler):

    original_shape = data.shape

    # Reshape: (samples, horizon, features)
    # -> (samples * horizon, features)
    data = data.reshape(-1, len(TARGET_FEATURES))

    # Reverse StandardScaler
    data = y_scaler.inverse_transform(data)

    # Reverse log1p for precipitation
    rainfall_index = TARGET_FEATURES.index(
        "precipitation_sum"
    )

    data[:, rainfall_index] = np.expm1(
        data[:, rainfall_index]
    )

    return data.reshape(original_shape)


# ==================================
# CALCULATE METRICS
# ==================================

def calculate_metrics(y_true, y_pred):

    results = []

    for i, feature in enumerate(TARGET_FEATURES):

        actual = y_true[:, :, i].reshape(-1)
        predicted = y_pred[:, :, i].reshape(-1)

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        results.append({
            "Variable": TARGET_NAMES[feature],
            "MAE": mae,
            "RMSE": rmse,
        })

    return pd.DataFrame(results)


def calculate_horizon_metrics(y_true, y_pred):

    results = []

    for day in range(y_true.shape[1]):

        for i, feature in enumerate(TARGET_FEATURES):

            actual = y_true[:, day, i]
            predicted = y_pred[:, day, i]

            mae = mean_absolute_error(
                actual,
                predicted,
            )

            rmse = np.sqrt(
                mean_squared_error(
                    actual,
                    predicted,
                )
            )

            results.append({
                "Forecast_Day": day + 1,
                "Variable": TARGET_NAMES[feature],
                "MAE": mae,
                "RMSE": rmse,
            })

    return pd.DataFrame(results)


# ==================================
# SAVE PREDICTIONS
# ==================================

def save_predictions(y_true, y_pred):

    df = pd.read_csv(RAW_FILE)
    dates = pd.to_datetime(df["date"])

    test_start = int(len(df) * 0.85)

    records = []

    for sample in range(len(y_true)):

        for day in range(y_true.shape[1]):

            target_date = dates.iloc[
                test_start + sample + day
            ]

            row = {
                "Sample": sample + 1,
                "Forecast_Day": day + 1,
                "Date": target_date.strftime("%Y-%m-%d"),
            }

            for i, feature in enumerate(TARGET_FEATURES):

                row[f"Actual_{feature}"] = y_true[
                    sample, day, i
                ]

                row[f"Predicted_{feature}"] = y_pred[
                    sample, day, i
                ]

            records.append(row)

    predictions_df = pd.DataFrame(records)

    output_path = REPORT_DIR / "predictions.csv"

    predictions_df.to_csv(
        output_path,
        index=False,
    )

    print("\nPredictions saved to:", output_path)


# ==================================
# MAIN
# ==================================

def main():

    print("===== WEATHER MODEL EVALUATION =====")

    model, checkpoint = load_model()

    X_test, Y_test, x_scaler, y_scaler = load_test_data()

    print("\nRunning predictions...")

    y_pred_scaled = predict(model, X_test)

    y_true_scaled = Y_test.numpy()

    # Convert to original units
    y_pred = inverse_transform(
        y_pred_scaled,
        y_scaler,
    )

    y_true = inverse_transform(
        y_true_scaled,
        y_scaler,
    )

    # Rainfall cannot be negative
    rainfall_index = TARGET_FEATURES.index(
        "precipitation_sum"
    )

    y_pred[:, :, rainfall_index] = np.maximum(
        y_pred[:, :, rainfall_index],
        0,
    )

    # Overall metrics
    metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    print("\n===== OVERALL TEST RESULTS =====")
    print(metrics.to_string(index=False))

    metrics.to_csv(
        REPORT_DIR / "overall_metrics.csv",
        index=False,
    )

    # Metrics for each forecast day
    horizon_metrics = calculate_horizon_metrics(
        y_true,
        y_pred,
    )

    print("\n===== METRICS BY FORECAST DAY =====")
    print(horizon_metrics.to_string(index=False))

    horizon_metrics.to_csv(
        REPORT_DIR / "horizon_metrics.csv",
        index=False,
    )

    # Save actual and predicted values
    save_predictions(y_true, y_pred)

    print("\n===== EVALUATION COMPLETED =====")
    print("Reports saved to:", REPORT_DIR)


if __name__ == "__main__":
    main()

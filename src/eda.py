
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. ĐỌC DỮ LIỆU
# ==========================================

DATA_PATH = "data/raw/weather_buon_ma_thuot.csv"
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

sns.set_theme(style="whitegrid")

print("===== DATASET =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Date range:", df["date"].min(), "->", df["date"].max())


# ==========================================
# 2. KIỂM TRA TÍNH LIÊN TỤC CỦA NGÀY
# ==========================================

expected_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

missing_dates = expected_dates.difference(df["date"])

print("\n===== DATE CONTINUITY =====")
print("Expected days:", len(expected_dates))
print("Missing dates:", len(missing_dates))

if len(missing_dates) > 0:
    print("Missing date examples:", missing_dates[:10])
else:
    print("All dates are continuous!")


# ==========================================
# 3. BIỂU ĐỒ NHIỆT ĐỘ
# ==========================================

plt.figure(figsize=(15, 5))

plt.plot(
    df["date"],
    df["temperature_2m_mean"],
    label="Mean temperature",
    linewidth=0.8
)

plt.plot(
    df["date"],
    df["temperature_2m_max"],
    label="Max temperature",
    alpha=0.5,
    linewidth=0.5
)

plt.plot(
    df["date"],
    df["temperature_2m_min"],
    label="Min temperature",
    alpha=0.5,
    linewidth=0.5
)

plt.title("Daily Temperature - Buon Ma Thuot")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "temperature.png", dpi=150)
plt.close()


# ==========================================
# 4. BIỂU ĐỒ LƯỢNG MƯA
# ==========================================

plt.figure(figsize=(15, 5))

plt.scatter(
    df["date"],
    df["precipitation_sum"],
    s=3,
    alpha=0.5
)

plt.title("Daily Precipitation - Buon Ma Thuot")
plt.xlabel("Date")
plt.ylabel("Precipitation (mm)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "precipitation.png",
    dpi=150
)

plt.close()

plt.title("Daily Precipitation - Buon Ma Thuot")
plt.xlabel("Date")
plt.ylabel("Precipitation (mm)")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "precipitation.png", dpi=150)
plt.close()


# ==========================================
# 5. BIỂU ĐỒ ĐỘ ẨM VÀ GIÓ
# ==========================================

fig, axes = plt.subplots(2, 1, figsize=(15, 8))

axes[0].plot(
    df["date"],
    df["relative_humidity_2m_mean"],
    linewidth=0.7
)
axes[0].set_title("Daily Relative Humidity")
axes[0].set_ylabel("Humidity (%)")

axes[1].plot(
    df["date"],
    df["wind_speed_10m_mean"],
    linewidth=0.7
)
axes[1].set_title("Daily Wind Speed")
axes[1].set_ylabel("Wind Speed (km/h)")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "humidity_wind.png", dpi=150)
plt.close()


# ==========================================
# 6. PHÂN PHỐI CÁC BIẾN THỜI TIẾT
# ==========================================

features = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "pressure_msl_mean",
    "cloud_cover_mean"
]

fig, axes = plt.subplots(3, 2, figsize=(13, 11))

for ax, feature in zip(axes.flat, features):
    sns.histplot(
        data=df,
        x=feature,
        kde=True,
        ax=ax
    )
    ax.set_title(feature)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "distributions.png", dpi=150)
plt.close()


# ==========================================
# 7. MA TRẬN TƯƠNG QUAN
# ==========================================

numeric_df = df.drop(columns=["date"])

correlation = numeric_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Weather Feature Correlation")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "correlation.png", dpi=150)
plt.close()


# ==========================================
# 8. PHÂN TÍCH THEO THÁNG
# ==========================================

df["month"] = df["date"].dt.month

monthly = df.groupby("month").agg({
    "temperature_2m_mean": "mean",
    "relative_humidity_2m_mean": "mean",
    "precipitation_sum": "mean",
    "wind_speed_10m_mean": "mean"
})

print("\n===== MONTHLY WEATHER STATISTICS =====")
print(monthly.round(2))

plt.figure(figsize=(12, 5))

sns.lineplot(
    data=monthly,
    x=monthly.index,
    y="temperature_2m_mean",
    marker="o",
    label="Temperature"
)

plt.title("Average Temperature by Month")
plt.xlabel("Month")
plt.ylabel("Temperature (°C)")
plt.xticks(range(1, 13))
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "monthly_temperature.png", dpi=150)
plt.close()


# ==========================================
# 9. PHÂN TÍCH LƯỢNG MƯA BẤT THƯỜNG
# ==========================================

print("\n===== HEAVY RAIN DAYS =====")

heavy_rain = df.nlargest(
    10,
    "precipitation_sum"
)[["date", "precipitation_sum"]]

print(heavy_rain.to_string(index=False))


# ==========================================
# 10. HOÀN THÀNH
# ==========================================

print("\nEDA completed successfully!")
print("Charts saved in:", OUTPUT_DIR.resolve())


# Monthly rainfall analysis

df["year_month"] = df["date"].dt.to_period("M")

monthly_rain = df.groupby("year_month")[
    "precipitation_sum"
].sum()

plt.figure(figsize=(15, 5))

monthly_rain.plot()

plt.title("Monthly Total Precipitation")
plt.xlabel("Year-Month")
plt.ylabel("Precipitation (mm)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "monthly_precipitation.png",
    dpi=150
)

plt.close()
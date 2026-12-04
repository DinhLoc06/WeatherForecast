
import requests
import pandas as pd
from pathlib import Path

# =====================================
# 1. CẤU HÌNH ĐỊA ĐIỂM VÀ THỜI GIAN
# =====================================

API_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 12.6667
LONGITUDE = 108.0382

START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

TIMEZONE = "Asia/Ho_Chi_Minh"

# =====================================
# 2. CÁC BIẾN THỜI TIẾT
# =====================================

DAILY_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "pressure_msl_mean",
    "cloud_cover_mean",
]

params = {
    "latitude": LATITUDE,
    "longitude": LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "daily": ",".join(DAILY_VARIABLES),
    "timezone": TIMEZONE,
    "wind_speed_unit": "kmh",
}

# =====================================
# 3. GỌI API
# =====================================

print("Dang tai du lieu thoi tiet...")
print("Dia diem: Buon Ma Thuot")
print(f"Thoi gian: {START_DATE} -> {END_DATE}")

try:
    response = requests.get(
        API_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    if data.get("error"):
        raise ValueError(data.get("reason"))

    # =================================
    # 4. CHUYỂN JSON THÀNH DATAFRAME
    # =================================

    daily_data = data["daily"]

    df = pd.DataFrame(daily_data)

    # Đổi tên cột thời gian
    df.rename(columns={"time": "date"}, inplace=True)

    # Chuyển date thành kiểu datetime
    df["date"] = pd.to_datetime(df["date"])

    # Sắp xếp theo ngày
    df.sort_values("date", inplace=True)

    # =================================
    # 5. KIỂM TRA DỮ LIỆU
    # =================================

    print("\n===== THONG TIN DU LIEU =====")

    print("So dong:", len(df))
    print("So cot:", len(df.columns))

    print("\n5 dong dau tien:")
    print(df.head())

    print("\nThong ke du lieu:")
    print(df.describe())

    print("\nSo gia tri thieu:")
    print(df.isnull().sum())

    # =================================
    # 6. LƯU FILE CSV
    # =================================

    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "weather_buon_ma_thuot.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== HOAN THANH =====")
    print("File da luu:", output_file.resolve())

    print("\nThong tin toa do:")
    print("Latitude:", data["latitude"])
    print("Longitude:", data["longitude"])
    print("Timezone:", data["timezone"])
    print("Elevation:", data.get("elevation"))

except requests.exceptions.RequestException as error:
    print("Loi ket noi API:", error)

except (KeyError, ValueError) as error:
    print("Loi xu ly du lieu:", error)

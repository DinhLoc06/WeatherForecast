# WeatherForecast – Dự báo thời tiết Buôn Ma Thuột bằng Deep Learning

## 1. Giới thiệu dự án

**WeatherForecast** là dự án xây dựng hệ thống dự báo thời tiết tại thành phố Buôn Ma Thuột, tỉnh Đắk Lắk, sử dụng các kỹ thuật Deep Learning với thư viện PyTorch.

Dự án khai thác dữ liệu thời tiết lịch sử để huấn luyện mô hình học máy, từ đó dự báo các thông số thời tiết trong 7 ngày tiếp theo dựa trên dữ liệu của 30 ngày trước đó.

### Mục tiêu

- Thu thập và phân tích dữ liệu thời tiết lịch sử tại Buôn Ma Thuột.
- Tiền xử lý dữ liệu phục vụ huấn luyện mô hình Deep Learning.
- Xây dựng mô hình LSTM bằng PyTorch.
- Tận dụng GPU NVIDIA và CUDA để tăng tốc quá trình huấn luyện.
- Đánh giá độ chính xác của mô hình thông qua các chỉ số MAE và RMSE.

## 2. Thông tin dự án

| Thông tin | Chi tiết |
|---|---|
| Tên dự án | WeatherForecast |
| Lĩnh vực | Artificial Intelligence / Deep Learning |
| Bài toán | Time Series Forecasting |
| Khu vực dự báo | Buôn Ma Thuột, Đắk Lắk, Việt Nam |
| Nguồn dữ liệu | Open-Meteo Historical Weather API |
| Thư viện Deep Learning | PyTorch |
| Mô hình | Long Short-Term Memory (LSTM) |
| Thời gian dữ liệu | 01/01/2016 – 31/12/2025 |
| Chu kỳ dữ liệu | Hằng ngày |
| Đầu vào | 30 ngày dữ liệu lịch sử |
| Đầu ra | Dự báo 7 ngày tiếp theo |

## 3. Công nghệ sử dụng

- **Python:** Ngôn ngữ lập trình chính.
- **PyTorch:** Xây dựng và huấn luyện mô hình Deep Learning.
- **CUDA:** Tăng tốc tính toán bằng GPU NVIDIA.
- **Pandas:** Đọc, xử lý và phân tích dữ liệu.
- **NumPy:** Tính toán và xử lý dữ liệu dạng mảng.
- **Scikit-learn:** Chuẩn hóa dữ liệu và đánh giá mô hình.
- **Matplotlib / Seaborn:** Trực quan hóa dữ liệu.
- **Joblib:** Lưu và tải các bộ chuẩn hóa dữ liệu.
- **Git / GitHub:** Quản lý mã nguồn.

## 4. Nguồn dữ liệu

Dữ liệu được thu thập từ **Open-Meteo Historical Weather API**.

- Website: https://open-meteo.com/
- API tài liệu: https://open-meteo.com/en/docs/historical-weather-api

Dữ liệu bao gồm 8 đặc trưng đầu vào:

| STT | Đặc trưng | Ý nghĩa |
|---|---|---|
| 1 | temperature_2m_mean | Nhiệt độ trung bình |
| 2 | temperature_2m_max | Nhiệt độ cao nhất |
| 3 | temperature_2m_min | Nhiệt độ thấp nhất |
| 4 | relative_humidity_2m_mean | Độ ẩm tương đối trung bình |
| 5 | precipitation_sum | Tổng lượng mưa |
| 6 | wind_speed_10m_mean | Tốc độ gió trung bình |
| 7 | pressure_msl_mean | Áp suất khí quyển trung bình |
| 8 | cloud_cover_mean | Độ che phủ mây trung bình |

### Các biến cần dự báo

Mô hình dự báo 4 thông số:

1. Nhiệt độ trung bình.
2. Độ ẩm tương đối trung bình.
3. Tổng lượng mưa.
4. Tốc độ gió trung bình.

## 5. Phương pháp thực hiện

### 5.1. Thu thập dữ liệu

Sử dụng Open-Meteo API để thu thập dữ liệu thời tiết lịch sử tại Buôn Ma Thuột trong giai đoạn 2016–2025.

Dữ liệu được lưu dưới định dạng CSV để phục vụ các bước xử lý tiếp theo.

### 5.2. Phân tích dữ liệu (EDA)

Thực hiện phân tích dữ liệu khám phá nhằm:

- Kiểm tra dữ liệu bị thiếu.
- Kiểm tra ngày bị trùng lặp.
- Phân tích sự thay đổi của nhiệt độ, độ ẩm, lượng mưa và tốc độ gió.
- Phân tích đặc điểm thời tiết theo tháng.
- Trực quan hóa dữ liệu bằng biểu đồ.

### 5.3. Tiền xử lý dữ liệu

Các bước tiền xử lý bao gồm:

- Chuyển đổi dữ liệu lượng mưa bằng phép biến đổi `log1p`.
- Chia dữ liệu theo thứ tự thời gian thành ba tập:
  - Training: 70%.
  - Validation: 15%.
  - Testing: 15%.
- Chuẩn hóa dữ liệu bằng StandardScaler.
- Xây dựng dữ liệu chuỗi thời gian với cửa sổ đầu vào 30 ngày và đầu ra 7 ngày.
- Chuyển đổi dữ liệu sang Tensor để sử dụng trong PyTorch.

Các bộ chuẩn hóa chỉ được fit trên tập Training nhằm hạn chế hiện tượng rò rỉ dữ liệu (Data Leakage).

### 5.4. Xây dựng mô hình LSTM

Mô hình sử dụng kiến trúc LSTM để học các mối quan hệ theo thời gian trong dữ liệu thời tiết.

Cấu hình mô hình hiện tại:

| Tham số | Giá trị |
|---|---|
| Input size | 8 |
| Hidden size | 64 |
| Number of layers | 2 |
| Output size | 4 |
| Forecast horizon | 7 |
| Dropout | 0.2 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | MSELoss |
| Epoch tối đa | 80 |
| Early stopping patience | 12 |

### 5.5. Huấn luyện mô hình

Mô hình được huấn luyện trên tập Training và đánh giá trên tập Validation.

Các kỹ thuật được sử dụng:

- Adam Optimizer.
- Mean Squared Error Loss.
- Gradient Clipping.
- ReduceLROnPlateau.
- Early Stopping.
- GPU Acceleration với CUDA khi có thiết bị tương thích.

Checkpoint của mô hình được lưu tại thư mục `models/`.

### 5.6. Đánh giá mô hình

Sử dụng tập Testing để đánh giá khả năng dự báo trên dữ liệu chưa được sử dụng trong quá trình huấn luyện.

Các chỉ số đánh giá:

- **MAE (Mean Absolute Error):** Sai số tuyệt đối trung bình.
- **RMSE (Root Mean Squared Error):** Căn bậc hai của sai số bình phương trung bình.

Các chỉ số được tính trên đơn vị thực tế của từng biến sau khi khôi phục phép chuẩn hóa và biến đổi lượng mưa.

## 6. Cấu trúc thư mục

```text
WeatherForecast/
│
├── data/
│   ├── raw/                 # Dữ liệu thời tiết gốc
│   └── processed/           # Dữ liệu sau tiền xử lý
│
├── models/                  # Mô hình và bộ chuẩn hóa
│
├── reports/
│   ├── figures/             # Biểu đồ phân tích dữ liệu
│   └── evaluation/           # Kết quả đánh giá mô hình
│
├── src/
│   ├── fetch_weather.py     # Thu thập dữ liệu thời tiết
│   ├── inspect_data.py      # Kiểm tra dữ liệu
│   ├── eda.py               # Phân tích dữ liệu
│   ├── preprocessing.py     # Tiền xử lý dữ liệu
│   ├── model.py              # Xây dựng mô hình LSTM
│   ├── train.py              # Huấn luyện mô hình
│   └── evaluate.py           # Đánh giá mô hình
│
├── check_gpu.py              # Kiểm tra khả năng sử dụng GPU CUDA
├── requirements.txt          # Danh sách thư viện
├── .gitignore
└── README.md
```

## 7. Cài đặt và sử dụng

### 7.1. Yêu cầu hệ thống

- Python 3.10 trở lên.
- GPU NVIDIA hỗ trợ CUDA (không bắt buộc, có thể chạy bằng CPU).
- Driver NVIDIA tương thích nếu sử dụng GPU.
- Git.

Cấu hình được chạy ban đầu:
- Python 3.13.7
- NVIDIA GeForce RTX 3050 6GB Laptop GPU
- Driver: 581.86

### 7.2. Clone repository

```bash
git clone https://github.com/DinhLoc06/WeatherForecast.git
cd WeatherForecast
```
### 7.3. Tạo môi trường ảo

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 7.4. Cài đặt thư viện

```powershell
pip install -r requirements.txt
```

Nếu muốn sử dụng GPU NVIDIA, cần cài đặt phiên bản PyTorch có hỗ trợ CUDA tương thích với hệ thống.

Tham khảo: https://pytorch.org/get-started/locally/

### 7.5. Kiểm tra GPU

```powershell
python check_gpu.py
```

Kiểm tra trực tiếp bằng Python:

```python
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 7.6. Chạy dự án

Thực hiện các bước theo thứ tự:

**Bước 1: Thu thập dữ liệu**

```powershell
python src/fetch_weather.py
```

**Bước 2: Kiểm tra dữ liệu**

```powershell
python src/inspect_data.py
```

**Bước 3: Phân tích dữ liệu**

```powershell
python src/eda.py
```

**Bước 4: Tiền xử lý dữ liệu**

```powershell
python src/preprocessing.py
```

**Bước 5: Huấn luyện mô hình**

```powershell
python src/train.py
```

**Bước 6: Đánh giá mô hình**

```powershell
python src/evaluate.py
```

Lưu ý: Cần hoàn thành bước thu thập và tiền xử lý dữ liệu trước khi huấn luyện. Không cần chạy lại các bước trước nếu dữ liệu và các file đầu ra tương ứng đã tồn tại và hợp lệ.

## 8. Kết quả đầu ra

Sau khi hoàn thành quy trình, dự án tạo ra các kết quả chính:

- Dữ liệu thời tiết lịch sử dạng CSV.
- Tensor dữ liệu Training, Validation và Testing.
- Mô hình LSTM đã huấn luyện.
- Các bộ chuẩn hóa dữ liệu.
- Biểu đồ phân tích dữ liệu.
- Bảng kết quả đánh giá MAE và RMSE.
- Dữ liệu dự báo và dữ liệu thực tế để so sánh.

## 9. Hướng phát triển

Một số hướng phát triển trong tương lai:

- Thử nghiệm thêm các kiến trúc GRU, BiLSTM và Transformer.
- So sánh hiệu quả giữa các mô hình dự báo.
- Tối ưu siêu tham số để cải thiện độ chính xác.
- Bổ sung dữ liệu thời tiết từ nhiều nguồn.
- Phát triển giao diện Web để trực quan hóa kết quả dự báo.
- Tích hợp API để cung cấp dữ liệu dự báo cho các ứng dụng khác.

## 10. Tác giả

**WeatherForecast – Weather Forecasting System for Buon Ma Thuot**
    Dự án của nhóm 7:
    - Nguyễn Đình Lộc
    - Lê Bùi Hoàng Phúc
    - Ybing Aliô Niê
Dự án học tập nghiên cứu ứng dụng Deep Learning trong bài toán dự báo chuỗi thời gian.

---

*Lưu ý: Các kết quả đánh giá cụ thể sẽ được cập nhật sau khi hoàn thành quá trình huấn luyện và kiểm thử mô hình trên tập Testing.*

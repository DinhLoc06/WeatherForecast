
import torch
import torch.nn as nn


class WeatherLSTM(nn.Module):

    def __init__(
        self,
        input_size=8,
        hidden_size=64,
        num_layers=2,
        output_size=4,
        horizon=7,
        dropout=0.2,
    ):
        super().__init__()

        self.horizon = horizon
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizon * output_size),
        )

    def forward(self, x):
        # x: (batch, 30, 8)

        lstm_out, (hidden, cell) = self.lstm(x)

        # Lấy trạng thái cuối cùng
        last_hidden = lstm_out[:, -1, :]

        # Dự báo 7 ngày x 4 biến
        output = self.fc(last_hidden)

        output = output.reshape(
            -1,
            self.horizon,
            self.output_size,
        )

        return output


if __name__ == "__main__":

    model = WeatherLSTM()

    dummy_input = torch.randn(32, 30, 8)
    prediction = model(dummy_input)

    print("Model architecture:")
    print(model)

    print("\nInput shape:", dummy_input.shape)
    print("Output shape:", prediction.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_params)

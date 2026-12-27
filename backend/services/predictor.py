import numpy as np
import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    def __init__(self, std=0.02):
        super(GaussianNoise, self).__init__()
        self.std = std

    def forward(self, x):
        if self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x


class Model(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, forecast_horizon=14):
        super(Model, self).__init__()

        self.noise = GaussianNoise(std=0.02)

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )

        self.fc = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, x):
        x = self.noise(x)
        out, _ = self.lstm(x)
        last_step_out = out[:, -1, :]
        return self.fc(last_step_out)


class Predictor:
    def __init__(self, model_path):
        self.device = torch.device("cpu")
        self.model = Model(input_size=24, hidden_size=64, num_layers=1, forecast_horizon=14).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def get_predict(self, x_tensor, scaler):
        x_tensor = x_tensor.to(self.device)

        with torch.no_grad():
            pred_scaled = self.model(x_tensor).cpu().numpy()

        pred_inv = scaler.inverse_transform(pred_scaled.reshape(-1, 1))
        pred_inv = np.round(pred_inv).astype(int).flatten()

        return pred_inv.tolist()

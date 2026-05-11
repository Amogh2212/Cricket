import json
import torch
import torch.nn as nn

class CricketShotLSTM(nn.Module):
    def __init__(self, input_size: int = 132, hidden_size: int = 128, num_layers: int = 2, num_classes: int = 8, dropout: float = 0.3):
        super().__init__()
        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.num_classes = num_classes
        self.dropout_p   = dropout

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout    = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]       # (batch, hidden_size)
        last_out = self.layer_norm(last_out)
        last_out = self.dropout(last_out)
        return self.classifier(last_out)  # logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_config(self, path: str, extra: dict | None = None):
        config = {
            "input_size":  self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers":  self.num_layers,
            "num_classes": self.num_classes,
            "dropout":     self.dropout_p,
        }
        if extra:
            config.update(extra)
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_config(cls, config_path: str) -> "CricketShotLSTM":
        with open(config_path) as f:
            config = json.load(f)
        model_keys = {"input_size", "hidden_size", "num_layers", "num_classes", "dropout"}
        return cls(**{key: config[key] for key in model_keys if key in config})

if __name__ == "__main__":
    model = CricketShotLSTM()
    print(f"Total trainable parameters: {model.count_parameters():,}")
    dummy = torch.randn(16, 30, 132)
    print(f"Output shape: {model(dummy).shape}")

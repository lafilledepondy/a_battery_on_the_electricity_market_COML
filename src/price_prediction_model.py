import torch
import torch.nn as nn


class PricePredictionModel(nn.Module):
    """hour-by-hour electricity price prediction model"""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 64), # 2 hidden layers with 64 neurons each
        dropout: float = 0.0,
    ) -> None:
        super().__init__() # calls the constructor (__init__) of the parent (nn) class
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}.")

        layers: list[nn.Module] = []
        in_features = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_features, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0: # !!! opt regularization technique; during training, it randomly deactivates some neurons --> reduces overfitting
                layers.append(nn.Dropout(dropout))
            in_features = hidden_dim

        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Example:
            input_dim = 4
            hidden_dims = (64, 64)
            
            B = number of examples (days)
            T = number of time steps (hours per day)
            p = number of features per hour

            input shape: (B, T, p) = (100, 24, 4)
            first hidden layer:
                (B, T, 4)  -> (B, T, 64)*
            second hidden layer:
                (B, T, 64)* -> (B, T, 64)**
            output layer:
                (B, T, 64)** -> (B, T, 1)

            after squeeze(-1):
                (B, T, 1) -> (B, T) = (100, 24)
            final output: one predicted electricity price per hour
        """
        return self.net(x).squeeze(-1)

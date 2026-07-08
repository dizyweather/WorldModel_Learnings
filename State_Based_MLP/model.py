import torch
from torch import nn


class StatePredictMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(StatePredictMLP, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, state, action):
        return self.model(x)
    
    class StatePredictMLP2Head(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super(StatePredictMLP, self).__init__()
        
        self.location_model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

        

    def forward(self, state, action):
        return self.model(x)
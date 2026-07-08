import torch
from torch import nn

class StatePredictMLP(nn.Module):
    def __init__(self, input_dim=8, output_dim=6, hidden_dim=128):
        super(StatePredictMLP, self).__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, state, action):
        # state: [x_circle, y_circle, x_square, y_square, theta_square]
        # action: [action_x, action_y]
        x = torch.cat((state, action), dim=-1)  # Concatenate state
        return self.model(x)
    
    class StatePredictMLP2Head(nn.Module):
        def __init__(self,hidden_dim=128):
            super(StatePredictMLP, self).__init__()
            
            # inputs x_circle, y_circle, x_square, y_square, action_x, action_y
            self.location_model = nn.Sequential(
                nn.Linear(6, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 4)
            )

            # inputs cos(theta_square), sin(theta_square), action_x, action_y
            self.orientation_model = nn.Sequential(
                nn.Linear(4, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)
            )

            

        def forward(self, state, action):
            location_input = torch.cat((state[:, :4], action), dim=-1)  # Concatenate state and action for location
            orientation_input = torch.cat((state[:, 4:], action), dim=-1)

            location_output = self.location_model(location_input)
            orientation_output = self.orientation_model(orientation_input)

            return torch.cat((location_output, orientation_output), dim=-1)  # Concatenate outputs
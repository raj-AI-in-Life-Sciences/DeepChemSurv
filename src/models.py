import torch
import torch.nn as nn


class DeepSurvLoss(nn.Module):
    """Negative Partial Log-Likelihood Loss for Cox Proportional Hazards with right-censoring."""

    def __init__(self):
        super().__init__()

    def forward(self, risk_predictions, times, events):
        times, idx = torch.sort(times, descending=True)
        risk_predictions = risk_predictions[idx]
        events = events[idx]

        exp_risk = torch.exp(risk_predictions)
        cum_sum_exp_risk = torch.cumsum(exp_risk, dim=0)

        uncensored_loss = risk_predictions - torch.log(cum_sum_exp_risk)
        loss = -torch.sum(uncensored_loss * events) / (torch.sum(events) + 1e-8)
        return loss


class DeepSurvNet(nn.Module):
    """Neural network for personalized log-hazard ratio estimation."""

    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1, bias=False),
        )

    def forward(self, x):
        return self.network(x)

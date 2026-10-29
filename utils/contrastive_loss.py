import torch
import torch.nn as nn
import torch.nn.functional as F

class InstanceLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
        z = torch.cat([z_i, z_j], dim=0)
        logits = (z @ z.T) / self.temperature

        diagonal = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        logits = logits.masked_fill(diagonal, torch.finfo(logits.dtype).min)

        targets = (torch.arange(2 * batch_size, device=z.device) + batch_size) % (2 * batch_size)
        return F.cross_entropy(logits, targets)
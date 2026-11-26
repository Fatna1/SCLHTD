import torch
import torch.nn as nn


def svpa_error_matrix(spectra, eps_den=1e-8):
    """SVPA verification (proposal, Sec. 3.1, step 2-3).

    Fits  x_i ~= a_ij * x_j + b_ij  per pair in closed form and returns the
    symmetric relative reconstruction error E[i,j] in (0, ~1).
    spectra: (N, B) raw pixel spectra (not AAE features).
    """
    N, B = spectra.shape
    s = spectra.float()
    sum_x = s.sum(dim=1)                 # (N,)
    sum_x2 = (s * s).sum(dim=1)          # (N,)
    C = s @ s.t()                        # (N,N), C[i,j] = sum_b x_i x_j

    # least squares for x_i ~ a*x_j + b
    denom = (B * sum_x2 - sum_x * sum_x).clamp(min=eps_den)          # (N,)
    a = (B * C - sum_x.unsqueeze(1) * sum_x.unsqueeze(0)) / denom.unsqueeze(0)
    b = (sum_x.unsqueeze(1) - a * sum_x.unsqueeze(0)) / B

    sse = (sum_x2.unsqueeze(1)
           - 2 * a * C
           - 2 * b * sum_x.unsqueeze(1)
           + a * a * sum_x2.unsqueeze(0)
           + 2 * a * b * sum_x.unsqueeze(0)
           + B * b * b).clamp(min=0)
    rel = torch.sqrt(sse) / sum_x2.unsqueeze(1).sqrt().clamp(min=eps_den)

    return torch.maximum(rel, rel.t())   # symmetric, conservative (both fit directions)


class SVPAInstanceLoss(nn.Module):
    """Simulation-Gated NT-Xent (proposal, Sec. 3.1, step 4).

    Identical to InstanceLoss except: every pair verified as same-material
    (material_mask) is REMOVED from the negative push and ADDED as a positive.
    With material_mask = identity this reduces exactly to InstanceLoss.
    """
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j, material_mask):
        N = z_i.size(0)
        device = z_i.device
        z = torch.cat([z_i, z_j], dim=0)                       # (2N, d)
        logits = (z @ z.t()) / self.temperature              # (2N, 2N)

        pix = torch.arange(2 * N, device=device) % N
        pair = (torch.arange(2 * N, device=device) + N) % (2 * N)
        eye = torch.eye(2 * N, dtype=torch.bool, device=device)
        min_val = torch.finfo(logits.dtype).min

        pos = material_mask[pix][:, pix]                       # verified same-material
        pos.scatter_(1, pair.unsqueeze(1), True)               # + the original positive pair
        pos = pos & ~eye

        num = torch.logsumexp(logits.masked_fill(~pos, min_val), dim=1)
        den = torch.logsumexp(logits.masked_fill(eye, min_val), dim=1)
        return (den - num).mean()
"""Energy-score loss (training) and energy distance (evaluation).

Training loss (Kovachki's board / ML for Inverse Problems eq. 11.22-11.23):
    D = E|x - y|_p^q - c * E|y - y'|_p^q,   x ~ data, y, y' ~ T(z),  c = 1/2
Evaluation metric (full energy distance, ~0 at a perfect fit):
    E = 2 E|x - y|^q - E|x - x'|^q - E|y - y'|^q
"""
import torch
import torch.nn as nn


def pairwise_dist(a, b, p=2.0, eps=1e-10):
    """l_p distances between every row of a (Na, d) and every row of b (Nb, d)."""
    diff = (a[:, None, :] - b[None, :, :]).abs()
    return (diff.pow(p).sum(-1) + eps).pow(1.0 / p)    # eps: no NaN grads at 0


def offdiag_mean(D):
    """Mean of a square matrix, excluding the diagonal (self-pairs)."""
    n = D.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=D.device)
    return D[mask].mean()


class EnergyLoss(nn.Module):
    """Expected energy score; minimized when T(z) has the data's distribution."""

    def __init__(self, p=2.0, q=1.0, c=0.5):
        super().__init__()
        self.p, self.q, self.c = p, q, c

    def forward(self, x, y):                 # x: data batch, y = T(z)
        attract = pairwise_dist(y, x, self.p).pow(self.q).mean()
        repel = offdiag_mean(pairwise_dist(y, y, self.p).pow(self.q))
        return attract - self.c * repel


@torch.no_grad()
def energy_distance(x, y, p=2.0, q=1.0):
    """Energy distance between the empirical distributions of x and y (evaluation only).

    Uses full means (diagonal included), so the value is always >= 0 and the
    noise floor is a positive number. Training keeps the unbiased off-diagonal
    version in EnergyLoss, which is what preserves the exact 1/2.
    """
    xy = pairwise_dist(x, y, p).pow(q).mean()
    xx = pairwise_dist(x, x, p).pow(q).mean()
    yy = pairwise_dist(y, y, p).pow(q).mean()
    return (2 * xy - xx - yy).item()


if __name__ == "__main__":
    # Self-checks: run `python losses.py` and look at the printed numbers.
    from data import sample_banana
    g = torch.Generator().manual_seed(0)
    a = sample_banana(2000, generator=g)
    b = sample_banana(2000, generator=g)
    gauss = torch.randn(2000, 2, generator=g)

    # 1) Two independent banana samples: small (this is the noise floor).
    print(f"ED(banana, banana):   {energy_distance(a, b):.4f}")
    # 2) Banana vs Gaussian: clearly larger.
    print(f"ED(banana, gaussian): {energy_distance(a, gauss):.4f}")

    # 3) Gradients are finite for both board settings, including q = 1/2.
    for p, q in [(2.0, 1.0), (1.0, 0.5)]:
        y = gauss.clone().requires_grad_(True)
        loss = EnergyLoss(p, q)(a, y)
        loss.backward()
        print(f"(p, q) = ({p}, {q}): loss {loss.item():.4f}, "
              f"grads finite: {torch.isfinite(y.grad).all().item()}")
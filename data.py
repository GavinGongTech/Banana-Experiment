"""Banana target from Parno's thesis, eq. (2.36).

    u1 = z1,  u2 = cos(z1) + NOISE * z2,   theta = R u,   z ~ N(0, I_2)

R is a 45-degree rotation (orthogonal), so R^{-1} = R^T.
All functions take/return tensors of shape (n, 2).
"""
import math
import torch

NOISE = 0.5                                                # Parno's 1/2
R = torch.tensor([[1.0, 1.0], [-1.0, 1.0]]) / math.sqrt(2.0)


def T_star(z):
    """Exact map: Gaussian samples z -> banana samples theta."""
    u = torch.stack([z[:, 0], torch.cos(z[:, 0]) + NOISE * z[:, 1]], dim=1)
    return u @ R.to(z).T                                   # theta = R u (row form)


def T_star_inverse(theta):
    """Inverse of T_star: banana samples theta -> Gaussian samples z."""
    u = theta @ R.to(theta)                                # u = R^T theta (row form)
    z1 = u[:, 0]
    z2 = (u[:, 1] - torch.cos(u[:, 0])) / NOISE
    return torch.stack([z1, z2], dim=1)


def sample_banana(n, generator=None):
    """Draw n banana samples."""
    z = torch.randn(n, 2, generator=generator)
    return T_star(z)


def log_density(theta):
    """Exact log-density of the banana at points theta."""
    u = theta @ R.to(theta)
    log_phi = lambda x: -0.5 * x**2 - 0.5 * math.log(2 * math.pi)
    return (log_phi(u[:, 0])
            + log_phi((u[:, 1] - torch.cos(u[:, 0])) / NOISE)
            - math.log(NOISE))


if __name__ == "__main__":
    # Self-checks: run `python data.py` and look at the printed numbers + plot.
    g = torch.Generator().manual_seed(0)

    # 1) Round trip: T_star_inverse(T_star(z)) should give back z (error ~1e-6).
    z = torch.randn(10_000, 2, generator=g)
    err = (T_star_inverse(T_star(z)) - z).abs().max().item()
    print(f"round-trip max error: {err:.2e}")

    # 2) Density should integrate to ~1 on a large grid.
    L, m = 7.0, 500
    xs = torch.linspace(-L, L, m)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([X.flatten(), Y.flatten()], dim=1)
    cell = (2 * L / (m - 1)) ** 2
    total = (log_density(pts).exp().sum() * cell).item()
    print(f"density integral: {total:.4f}")

    # 3) Plot samples over true density contours (compare to Parno Fig. 2-5a).
    import matplotlib.pyplot as plt
    theta = sample_banana(5_000, generator=g)
    dens = log_density(pts).exp().reshape(m, m)
    plt.figure(figsize=(5, 5))
    plt.scatter(theta[:, 0], theta[:, 1], s=2, alpha=0.3)
    plt.contour(X, Y, dens, levels=8)
    plt.xlim(-4, 4); plt.ylim(-4, 4); plt.gca().set_aspect("equal")
    plt.title("Banana samples over true density")
    plt.savefig("banana_check.png", dpi=150, bbox_inches="tight")
    print("saved banana_check.png")
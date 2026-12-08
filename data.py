"""Target distributions in R^2.

Banana (Parno's thesis, eq. 2.36):
    u1 = z1,  u2 = cos(z1) + NOISE * z2,   theta = R u,   z ~ N(0, I_2)
    R is a 45-degree rotation (orthogonal), so R^{-1} = R^T.

Circle (non-uniform distribution on the unit circle):
    angle  t ~ mixture of von Mises bumps,   x = (cos t, sin t)
    Sampled through its exact 1D map  z -> t = F^{-1}(Phi(z)),  z ~ N(0, 1).

All point tensors have shape (n, 2).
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


# ===================== circle target =====================
CIRCLE_WEIGHTS = (0.7, 0.3)            # 70% of the mass in bump 1, 30% in bump 2
CIRCLE_CENTERS = (0.0, math.pi)        # bump 1 on the right, bump 2 on the left
CIRCLE_KAPPA = 4.0                     # concentration: larger = narrower bumps (~1/sqrt(kappa) rad wide)

_GRID = torch.linspace(-math.pi, math.pi, 20_001, dtype=torch.float64)   # angle grid for the CDF


def angle_density(t):
    """Exact density of the angle t (radians), a mixture of von Mises bumps."""
    norm = 2 * math.pi * torch.special.i0(torch.tensor(CIRCLE_KAPPA, dtype=torch.float64)).item()
    return sum(w * torch.exp(CIRCLE_KAPPA * torch.cos(t - mu)) / norm
               for w, mu in zip(CIRCLE_WEIGHTS, CIRCLE_CENTERS))


# CDF of the angle on the grid (trapezoid rule), used to invert it.
_PDF = angle_density(_GRID)
_CDF = torch.cat([torch.zeros(1, dtype=torch.float64),
                  torch.cumsum((_PDF[1:] + _PDF[:-1]) / 2 * (_GRID[1] - _GRID[0]), 0)])
_CDF = _CDF / _CDF[-1]


def angle_icdf(u):
    """Inverse CDF of the angle: u in [0, 1] -> t in [-pi, pi] (linear interpolation on the grid)."""
    u64 = u.detach().cpu().to(torch.float64).clamp(0.0, 1.0)     # CPU first: MPS has no float64
    i = torch.searchsorted(_CDF, u64).clamp(1, len(_CDF) - 1)
    c0, c1 = _CDF[i - 1], _CDF[i]
    t = _GRID[i - 1] + (u64 - c0) / (c1 - c0).clamp_min(1e-300) * (_GRID[i] - _GRID[i - 1])
    return t.to(dtype=u.dtype, device=u.device)


def circle_map(z):
    """Exact smooth map from a 1D Gaussian to the circle target: z (n, 1) -> points (n, 2)."""
    u = 0.5 * (1 + torch.erf(z[:, 0] / math.sqrt(2.0)))   # Phi(z): Gaussian -> uniform
    t = angle_icdf(u)                                       # uniform -> angle distribution
    return torch.stack([torch.cos(t), torch.sin(t)], dim=1)


def sample_circle(n, generator=None):
    """Draw n points from the circle target."""
    z = torch.randn(n, 1, generator=generator)
    return circle_map(z)


def to_angle(x):
    """Angle of points x (n, 2), in (-pi, pi]."""
    return torch.atan2(x[:, 1], x[:, 0])



def manifold_error(x):
    """Average distance of points x (n, 2) from the unit circle. Exactly 0 for true data."""
    return (x.norm(dim=1) - 1).abs().mean().item()


def circular_w1(a, b, n_grid=4096):
    """1-Wasserstein distance between two sets of angles a, b (radians) on the circle.

    Uses the circle formula  W1 = min_alpha  integral |F_a - F_b - alpha| d(theta),
    where F_a, F_b are the empirical CDFs; the minimizing alpha is the median of F_a - F_b.
    Unlike plain 1D W1 on [-pi, pi], this treats angles near +pi and -pi as close.
    """
    grid = torch.linspace(-math.pi, math.pi, n_grid + 1, dtype=torch.float64)[:-1]
    cdf = lambda t: torch.searchsorted(t.detach().cpu().double().sort()[0], grid, right=True) / len(t)
    d = cdf(a) - cdf(b)
    return (2 * math.pi * (d - d.median()).abs().mean()).item()

SAMPLERS = {"banana": sample_banana, "circle": sample_circle}


def _check_circle():
    """Self-checks for the circle target: run `python data.py circle`."""
    import matplotlib.pyplot as plt
    g = torch.Generator().manual_seed(0)
    x = sample_circle(20_000, generator=g)
    t = to_angle(x)

    # 1) Every point lies on the unit circle (error ~1e-7).
    print(f"max distance from circle: {(x.norm(dim=1) - 1).abs().max().item():.2e}")

    # 2) The angular density integrates to 1.
    total = torch.trapezoid(angle_density(_GRID), _GRID).item()
    print(f"angular density integral: {total:.4f}")

    # 3) Fraction of points on the right half (|t| < pi/2): sample vs exact.
    right = lambda a: (a.abs() < math.pi / 2).double()
    exact = torch.trapezoid(angle_density(_GRID) * right(_GRID), _GRID).item()
    print(f"right-half fraction: sample {right(t).mean().item():.4f}, exact {exact:.4f}")

    # 4) Plot: points on the circle, and angle histogram vs the true density.
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    ax[0].scatter(x[:3000, 0], x[:3000, 1], s=2, alpha=0.2)
    ax[0].set_xlim(-1.5, 1.5); ax[0].set_ylim(-1.5, 1.5); ax[0].set_aspect("equal")
    ax[0].set_title("circle samples")
    ax[1].hist(t.numpy(), bins=100, density=True, alpha=0.5, label="sample angles")
    ax[1].plot(_GRID.numpy(), angle_density(_GRID).numpy(), "k", lw=1.5, label="true density")
    ax[1].set_xlabel("angle (rad)"); ax[1].legend(); ax[1].set_title("angular distribution")
    fig.tight_layout(); fig.savefig("circle_check.png", dpi=150); plt.close(fig)
    print("saved circle_check.png")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "circle":
        _check_circle()
        raise SystemExit
    # Banana self-checks: run `python data.py` and look at the printed numbers + plot.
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
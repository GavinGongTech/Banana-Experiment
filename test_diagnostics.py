"""Sanity test for the rotated-T* check: apply rotation_check to maps where we
already know the right answer, and compare the printed numbers to the expected ones.

Run:  python test_diagnostics.py
"""
import math
import torch

from data import T_star
from evaluate import rotation_check

torch.manual_seed(0)
z2 = torch.randn(2000, 2)


def rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return torch.tensor([[c, -s], [s, c]])


def swirl(z, a=1.0):
    """Rotate each point by an angle a*|z|: preserves N(0, I) but is nonlinear."""
    r = z.norm(dim=1)
    c, s = torch.cos(a * r), torch.sin(a * r)
    return torch.stack([c * z[:, 0] - s * z[:, 1], s * z[:, 0] + c * z[:, 1]], dim=1)


reflect = torch.tensor([[1.0, 0.0], [0.0, -1.0]])
P = torch.linalg.qr(torch.randn(4, 4))[0][:2]       # 2 x 4 with orthonormal rows
z4 = torch.randn(2000, 4)

cases = [
    # name, map, latent samples, expected result
    ("T*(Q z), Q = 30 deg rotation", lambda z: T_star(z @ rot(30).T), z2,
     "R2 1, orth 0, sing.vals [1, 1], det +1, angle 30"),
    ("T*(F z), F = reflection", lambda z: T_star(z @ reflect.T), z2,
     "R2 1, orth 0, sing.vals [1, 1], det -1"),
    ("T*(2 z), stretched (NOT exact)", lambda z: T_star(2 * z), z2,
     "R2 1, orth ~4.24, sing.vals [2, 2], det +4"),
    ("T*(swirl z), exact but nonlinear", lambda z: T_star(swirl(z)), z2,
     "R2 clearly below 1"),
    ("T*(P z), k = 4, orthonormal P", lambda z: T_star(z @ P.T), z4,
     "R2 1, orth 0, sing.vals [1, 1]"),
]

for name, T, z, expected in cases:
    out, _, _ = rotation_check(T, z)
    line = (f"R2 {out['linear_R2']:.3f}, orth {out['orth_error']:.3f}, "
            f"sing.vals {[round(v, 3) for v in out['singular_values']]}")
    if "det_A" in out:
        line += f", det {out['det_A']:+.3f}, angle {out['angle_deg']:.1f}"
    print(f"{name}\n    got:      {line}\n    expected: {expected}\n")
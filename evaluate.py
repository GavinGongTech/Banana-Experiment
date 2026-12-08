"""Analysis of saved runs (works on results/ after training).

Summary + curves for all runs:   python evaluate.py
Map diagnostics for one run:     python evaluate.py --diagnose results/<run_name>
Compare diagnosed runs:          python evaluate.py --compare "results/*_k2_*"
"""
import argparse, glob, json, math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.func import jacrev, vmap

from data import sample_banana, T_star_inverse
from losses import pairwise_dist
from model import make_T

KEYS = ["p", "q", "c", "k", "activation", "width", "n_train", "lr", "batch", "steps", "cosine"]


# ---------- loading ----------
def run_dirs(results_dir):
    return [d for d in sorted(Path(results_dir).iterdir()) if (d / "metrics.csv").exists()]


def load_run(path):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    return cfg, pd.read_csv(path / "metrics.csv"), torch.load(path / "samples.pt")


def eval_data(cfg):
    """Rebuild the exact train/test sets from train.py (same fixed seeds)."""
    train = sample_banana(cfg["n_train"], torch.Generator().manual_seed(1000))
    test = sample_banana(cfg["n_eval"], torch.Generator().manual_seed(2000))
    return train[: cfg["n_eval"]], test


# ---------- independent metrics (not used in training) ----------
@torch.no_grad()
def mmd_gaussian(x, y, bw):
    """Squared MMD with a Gaussian kernel (biased estimate, always >= 0)."""
    K = lambda a, b: torch.exp(-pairwise_dist(a, b).pow(2) / (2 * bw**2))
    return (K(x, x).mean() + K(y, y).mean() - 2 * K(x, y).mean()).item()


@torch.no_grad()
def sliced_w2(x, y, n_dirs=200, seed=0):
    """Sliced 2-Wasserstein: average 1D W2 over random directions (equal sizes)."""
    dirs = torch.randn(x.shape[1], n_dirs, generator=torch.Generator().manual_seed(seed))
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    px, py = (x @ dirs).sort(0)[0], (y @ dirs).sort(0)[0]
    return (px - py).pow(2).mean().sqrt().item()


def median_bandwidth(x):
    D = pairwise_dist(x, x)
    return D[~torch.eye(len(x), dtype=torch.bool)].median().item()


# ---------- cross-run summary ----------
def summarize(results_dir="results"):
    rows = []
    for path in run_dirs(results_dir):
        cfg, m, s = load_run(path)
        train, test = eval_data(cfg)
        y, bw = s["y_eval"], median_bandwidth(test)
        rows.append({
            **{k: cfg.get(k) for k in KEYS}, "seed": cfg["seed"], "run": path.name,
            "ed_ratio_last3": m["ed_test_over_floor"].tail(3).mean(),   # smooths one-off spikes
            "train_test_gap": (m["ed_test"] - m["ed_train"]).iloc[-1],
            "mmd_ratio": mmd_gaussian(y, test, bw) / mmd_gaussian(train, test, bw),
            "sw2_ratio": sliced_w2(y, test) / sliced_w2(train, test),
        })
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_dir) / "summary_runs.csv", index=False)

    metrics = ["ed_ratio_last3", "mmd_ratio", "sw2_ratio", "train_test_gap"]
    keys = [k for k in KEYS if k in df.columns]
    grouped = df.groupby(keys, dropna=False)[metrics].agg(["mean", "std"])
    grouped[("n_seeds", "")] = df.groupby(keys, dropna=False).size()
    grouped.to_csv(Path(results_dir) / "summary_grouped.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(grouped.round(3))
    return df, grouped


BOARD_SETTINGS = {(2.0, 1.0), (1.0, 0.5)}      # the two (p, q) settings from the board


def _curves_figure(groups, title, out_path):
    fig, ax = plt.subplots(figsize=(9, 5))
    styles = ["-", "--", ":", "-."]
    for i, (label, ms) in enumerate(sorted(groups.items())):
        mean = pd.concat(ms).groupby("step")["ed_test_over_floor"].mean()
        ax.plot(mean.index, mean.values, ls=styles[(i // 10) % 4],   # new style every 10 colors
                label=f"{label} ({len(ms)} seeds)")
    ax.axhline(1.0, color="k", ls="--", lw=1, label="noise floor")
    ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("ED test / floor")
    ax.set_title(title); ax.legend(fontsize=6); fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"saved {out_path}")


def plot_curves(results_dir="results"):
    """ED test / floor vs step, averaged over seeds; one figure for all runs, plus
    separate figures for the main grid (board losses, c = 1/2) and everything else."""
    groups = {"all": {}, "main": {}, "other": {}}
    for path in run_dirs(results_dir):
        cfg = json.loads((path / "config.json").read_text())
        label = path.name.rsplit("_seed", 1)[0]
        is_main = cfg["c"] == 0.5 and (cfg["p"], cfg["q"]) in BOARD_SETTINGS
        for key in ["all", "main" if is_main else "other"]:
            groups[key].setdefault(label, []).append(pd.read_csv(path / "metrics.csv"))
    out = Path(results_dir)
    _curves_figure(groups["all"], "all runs", out / "curves.png")
    if groups["main"]:
        _curves_figure(groups["main"], "main grid: board losses, c = 1/2", out / "curves_main.png")
    if groups["other"]:
        _curves_figure(groups["other"], "controls and other settings", out / "curves_controls.png")


# ---------- map diagnostics for one run ----------
@torch.no_grad()
def rotation_check(T, z):
    """Is T(z) = T*(A z) for some A with orthonormal rows (a rotation/reflection)?

    Step 1: w = T*^{-1}(T(z))   (if T = T* o A, then w = A z exactly)
    Step 2: least-squares fit w ~ A z; R2 = fraction of w explained linearly
    Step 3: orth_error = ||A A^T - I||  (0 iff A z is a *standard* Gaussian)
    Extra:  singular values of A (all 1 for an orthonormal A); for k = 2 also
            det(A) (+1 rotation, -1 reflection) and the rotation angle.
    """
    w = T_star_inverse(T(z))
    A = torch.linalg.lstsq(z, w).solution.T            # 2 x k
    pred = z @ A.T
    out = {
        "linear_R2": (1 - (w - pred).pow(2).sum() / (w - w.mean(0)).pow(2).sum()).item(),
        "orth_error": (A @ A.T - torch.eye(2)).norm().item(),
        "singular_values": torch.linalg.svdvals(A).tolist(),
        "A": A.tolist(),
    }
    if A.shape[1] == 2:
        out["det_A"] = torch.linalg.det(A).item()
        out["angle_deg"] = math.degrees(math.atan2(A[1, 0].item(), A[0, 0].item()))
    return out, w, pred


def latent_lines(k, n_lines=13, n_pts=200, L=3.0):
    """Grid lines in the first two latent coordinates (others held at 0)."""
    t = torch.linspace(-L, L, n_pts)
    if k == 1:
        return [t[:, None]]
    lines = []
    for v in torch.linspace(-L, L, n_lines):
        for a, b in [(t, v.expand(n_pts)), (v.expand(n_pts), t)]:
            z = torch.zeros(n_pts, k); z[:, 0], z[:, 1] = a, b
            lines.append(z)
    return lines


def diagnose(run_path):
    path = Path(run_path)
    cfg, _, s = load_run(path)
    k = cfg["k"]
    T = make_T(k, cfg["width"], cfg["activation"])
    T.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    _, test = eval_data(cfg)
    z = s["z_eval"]
    with torch.no_grad():
        y = T(z)
    J = vmap(jacrev(T))(z).detach()                  # Jacobians, shape (n, 2, k)
    out = {"latent_usage": J.norm(dim=1).mean(0).tolist()}   # avg |dT/dz_j| per input

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    # (a) where a grid of latent points lands
    ax = axes[0]
    ax.scatter(test[:, 0], test[:, 1], s=1, alpha=0.2, c="gray")
    with torch.no_grad():
        for i, line in enumerate(latent_lines(k)):
            ax.plot(*T(line).T, lw=0.7, color="tab:blue" if i % 2 == 0 else "tab:orange")
    ax.set_xlim(-4, 4); ax.set_ylim(-4, 4); ax.set_aspect("equal")
    ax.set_title("pushforward of the latent line" if k == 1
                 else "grid pushforward (blue: vary z1, orange: vary z2)")

    if k == 2:
        # (b) Jacobian determinant over the latent plane: sign changes = folding
        g = torch.linspace(-3, 3, 120)
        Z1, Z2 = torch.meshgrid(g, g, indexing="xy")
        zg = torch.stack([Z1.flatten(), Z2.flatten()], 1)
        det = torch.linalg.det(vmap(jacrev(T))(zg)).detach().reshape(120, 120)
        vmax = det.abs().max().item()
        im = axes[1].imshow(det, origin="lower", extent=[-3, 3, -3, 3], cmap="RdBu_r",
                            vmin=-vmax, vmax=vmax)              # red: det > 0, blue: det < 0
        fig.colorbar(im, ax=axes[1], label="det (red > 0, blue < 0)")
        axes[1].set_xlabel("z1"); axes[1].set_ylabel("z2")
        d = torch.linalg.det(J)
        out["folded_share"] = min((d > 0).float().mean(), (d < 0).float().mean()).item()
        axes[1].set_title(f"det dT/dz (folded share {out['folded_share']:.3f})")
    else:
        axes[1].axis("off")

    if k >= 2:
        # (c) is T ~ T* o (linear map)?  w = T*^{-1}(T(z)) should be ~ A z
        rc, w, pred = rotation_check(T, z)
        out.update(rc)
        axes[2].scatter(pred.flatten(), w.flatten(), s=1, alpha=0.3)
        axes[2].plot([-4, 4], [-4, 4], "k--", lw=1)
        axes[2].set_xlabel("A z"); axes[2].set_ylabel("T*^-1(T(z))")
        axes[2].set_title(f"rotated-T* check: R2 {out['linear_R2']:.3f}, "
                          f"orth err {out['orth_error']:.3f}")
    else:
        axes[2].axis("off")

    fig.suptitle(path.name, fontsize=9); fig.tight_layout()
    fig.savefig(path / "diagnostics.png", dpi=150); plt.close(fig)
    (path / "diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "A"}, indent=2))
    print(f"saved {path / 'diagnostics.png'}")


def compare(pattern):
    """Print the rotation-check numbers for every diagnosed run matching a glob."""
    for d in sorted(Path(p) for p in glob.glob(pattern)):
        f = d / "diagnostics.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if "linear_R2" not in r:                      # k = 1: rotation check not defined
            print(f"{d.name}\n    (k = 1: rotation check not applicable)")
            continue
        line = (f"{d.name}\n    R2 {r['linear_R2']:.3f}  orth {r['orth_error']:.3f}  "
                f"sing.vals {[round(v, 3) for v in r.get('singular_values', [])]}")
        if "det_A" in r:
            line += f"  det {r['det_A']:+.3f}  angle {r['angle_deg']:7.1f} deg"
        if "folded_share" in r:
            line += f"  folded {r['folded_share']:.3f}"
        print(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--diagnose", default=None, help="path to one run folder")
    parser.add_argument("--compare", default=None,
                        help="glob of run folders (already diagnosed) to compare, e.g. 'results/*_k2_*'")
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    elif args.diagnose:
        diagnose(args.diagnose)
    else:
        summarize(args.results)
        plot_curves(args.results)
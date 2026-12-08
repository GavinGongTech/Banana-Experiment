"""Analysis of saved runs (works on results/ after training).

Summary + curves for all runs:   python evaluate.py
Map diagnostics for one run:     python evaluate.py --diagnose results/<run_name>
Compare diagnosed runs:          python evaluate.py --compare "results/*_k2_*"

Works for both targets: banana outputs are exactly as before; circle runs get their own
summary table (summary_grouped_circle.csv), curve figures (circle_curves_*.png) and diagnostics.
"""
import argparse, glob, json, math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.func import jacrev, vmap

from data import (SAMPLERS, T_star_inverse, angle_density, circle_map,
                  circular_w1, manifold_error, to_angle)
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


def target_of(cfg):
    """Target of a run; runs from before the --target option are banana runs."""
    return cfg.get("target", "banana")


def eval_data(cfg):
    """Rebuild the exact train/test sets from train.py (same fixed seeds, same target)."""
    sample = SAMPLERS[target_of(cfg)]
    train = sample(cfg["n_train"], torch.Generator().manual_seed(1000))
    test = sample(cfg["n_eval"], torch.Generator().manual_seed(2000))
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
        row = {
            "target": target_of(cfg),
            **{k: cfg.get(k) for k in KEYS}, "seed": cfg["seed"], "run": path.name,
            "ed_ratio_last3": m["ed_test_over_floor"].tail(3).mean(),   # smooths one-off spikes
            "train_test_gap": (m["ed_test"] - m["ed_train"]).iloc[-1],
            "mmd_ratio": mmd_gaussian(y, test, bw) / mmd_gaussian(train, test, bw),
            "sw2_ratio": sliced_w2(y, test) / sliced_w2(train, test),
        }
        if row["target"] == "circle":
            row["manifold_err_last3"] = m["manifold_err"].tail(3).mean()
            row["angle_ratio_last3"] = m["angle_w1_over_floor"].tail(3).mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(Path(results_dir) / "summary_runs.csv", index=False)

    out = {}
    for target, suffix, metrics in [
        ("banana", "", ["ed_ratio_last3", "mmd_ratio", "sw2_ratio", "train_test_gap"]),
        ("circle", "_circle", ["manifold_err_last3", "angle_ratio_last3", "ed_ratio_last3",
                               "mmd_ratio", "sw2_ratio", "train_test_gap"]),
    ]:
        sub = df[df["target"] == target]
        if sub.empty:
            continue
        keys = [k for k in KEYS if k in sub.columns]
        grouped = sub.groupby(keys, dropna=False)[metrics].agg(["mean", "std"])
        grouped[("n_seeds", "")] = sub.groupby(keys, dropna=False).size()
        grouped.to_csv(Path(results_dir) / f"summary_grouped{suffix}.csv")
        print(f"\n===== {target} =====")
        with pd.option_context("display.width", 250, "display.max_columns", 40):
            print(grouped.round(3))
        out[target] = grouped
    return df, out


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


def _circle_curves_figure(groups, title, out_path):
    """Three panels: ED / floor, manifold error, angular W1 / floor (all vs step)."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    cols = [("ed_test_over_floor", "ED test / floor", 1.0),
            ("manifold_err", "manifold error (mean | |y| - 1 |)", None),
            ("angle_w1_over_floor", "angular W1 / floor", 1.0)]
    styles = ["-", "--", ":", "-."]
    for i, (label, ms) in enumerate(sorted(groups.items())):
        df = pd.concat(ms)
        for ax, (col, _, _) in zip(axes, cols):
            mean = df.groupby("step")[col].mean()
            ax.plot(mean.index, mean.values, ls=styles[(i // 10) % 4],
                    label=f"{label} ({len(ms)} seeds)")
    for ax, (_, ylabel, floor) in zip(axes, cols):
        if floor is not None:
            ax.axhline(floor, color="k", ls="--", lw=1, label="noise floor")
        ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel(ylabel)
    axes[0].legend(fontsize=5)
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(out_path, dpi=150); plt.close(fig)
    print(f"saved {out_path}")


def plot_curves(results_dir="results"):
    """Metric vs step, averaged over seeds. Banana: curves.png, curves_main.png,
    curves_controls.png (as before). Circle: circle_curves_main.png, circle_curves_controls.png."""
    groups = {t: {"all": {}, "main": {}, "other": {}} for t in ["banana", "circle"]}
    for path in run_dirs(results_dir):
        cfg = json.loads((path / "config.json").read_text())
        label = path.name.rsplit("_seed", 1)[0]
        is_main = cfg["c"] == 0.5 and (cfg["p"], cfg["q"]) in BOARD_SETTINGS
        for key in ["all", "main" if is_main else "other"]:
            groups[target_of(cfg)][key].setdefault(label, []).append(pd.read_csv(path / "metrics.csv"))
    out = Path(results_dir)
    g = groups["banana"]
    if g["all"]:
        _curves_figure(g["all"], "all runs", out / "curves.png")
    if g["main"]:
        _curves_figure(g["main"], "main grid: board losses, c = 1/2", out / "curves_main.png")
    if g["other"]:
        _curves_figure(g["other"], "controls and other settings", out / "curves_controls.png")
    g = groups["circle"]
    if g["main"]:
        _circle_curves_figure(g["main"], "circle, main grid: board losses, c = 1/2",
                              out / "circle_curves_main.png")
    if g["other"]:
        _circle_curves_figure(g["other"], "circle, controls and other settings",
                              out / "circle_curves_controls.png")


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
    if target_of(cfg) == "circle":
        return diagnose_circle(path, cfg, s)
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


def diagnose_circle(path, cfg, s):
    """Diagnostics for a circle run: on the circle? right angles? how does the map behave?"""
    k = cfg["k"]
    T = make_T(k, cfg["width"], cfg["activation"])
    T.load_state_dict(torch.load(path / "model.pt", map_location="cpu"))
    train, test = eval_data(cfg)
    z = s["z_eval"]
    with torch.no_grad():
        y = T(z)
    J = vmap(jacrev(T))(z).detach()                       # (n, 2, k)
    r_hat = y / y.norm(dim=1, keepdim=True)                # unit vector pointing away from origin
    radial = torch.einsum("ni,nik->nk", r_hat, J)         # how fast each input moves the radius
    test_angles = to_angle(test)
    out = {
        "manifold_err": manifold_error(y),
        "angle_w1": circular_w1(to_angle(y), test_angles),
        "angle_w1_floor": circular_w1(to_angle(train), test_angles),
        "latent_usage": J.norm(dim=1).mean(0).tolist(),
        # share of the map's local stretching that points OFF the circle (0 for an exact map)
        "radial_share": (radial.norm(dim=1) / J.flatten(1).norm(dim=1).clamp_min(1e-12)).mean().item(),
    }
    out["angle_w1_over_floor"] = out["angle_w1"] / out["angle_w1_floor"]
    if k >= 2:
        sv = torch.linalg.svdvals(J)                       # (n, 2): sigma1 >= sigma2
        # an exact map onto a curve has a rank-1 Jacobian, so sigma2 / sigma1 = 0
        out["sigma_ratio"] = (sv[:, 1] / sv[:, 0].clamp_min(1e-12)).mean().item()

    fig, axes = plt.subplots(1, 4, figsize=(21, 5))
    # (a) generated points vs the circle
    ax = axes[0]
    ax.scatter(test[:, 0], test[:, 1], s=2, alpha=0.2, c="gray", label="true")
    ax.scatter(y[:, 0], y[:, 1], s=2, alpha=0.3, c="tab:orange", label="T(z)")
    th = torch.linspace(-math.pi, math.pi, 400)
    ax.plot(torch.cos(th), torch.sin(th), "k", lw=0.8)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
    ax.legend(markerscale=4); ax.set_title(f"samples (manifold err {out['manifold_err']:.4f})")
    # (b) radius histogram: a spike at 1 means "on the circle"
    ax = axes[1]
    ax.hist(y.norm(dim=1).numpy(), bins=100, range=(0, 2))
    ax.axvline(1.0, color="k", ls="--", lw=1)
    ax.set_xlabel("|T(z)|"); ax.set_title("radius of generated points")
    # (c) angle histogram vs the true angular density
    ax = axes[2]
    grid = torch.linspace(-math.pi, math.pi, 400)
    ax.hist(to_angle(y).numpy(), bins=80, range=(-math.pi, math.pi), density=True, alpha=0.5,
            label="T(z) angles")
    ax.plot(grid, angle_density(grid.double()).numpy(), "k", lw=1.5, label="true density")
    ax.set_xlabel("angle (rad)"); ax.legend()
    ax.set_title(f"angles (W1 {out['angle_w1_over_floor']:.1f}x floor)")
    # (d) k = 1: learned angle along the latent line vs the exact map; k >= 2: sigma2/sigma1
    ax = axes[3]
    if k == 1:
        zl = torch.linspace(-3, 3, 400)[:, None]
        with torch.no_grad():
            ax.plot(zl[:, 0], to_angle(T(zl)), ".", ms=2, label="learned T")
        ax.plot(zl[:, 0], to_angle(circle_map(zl)), "k", lw=1, label="exact circle_map")
        ax.set_xlabel("z"); ax.set_ylabel("angle of output (rad)"); ax.legend()
        ax.set_title("angle along the latent line")
    else:
        ax.hist((sv[:, 1] / sv[:, 0]).numpy(), bins=50, range=(0, 1))
        ax.set_xlabel("sigma2 / sigma1 of the Jacobian")
        ax.set_title(f"rank-1-ness (mean {out['sigma_ratio']:.3f}; 0 = maps onto a curve)")

    fig.suptitle(path.name, fontsize=9); fig.tight_layout()
    fig.savefig(path / "diagnostics.png", dpi=150); plt.close(fig)
    (path / "diagnostics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"saved {path / 'diagnostics.png'}")


def compare(pattern):
    """Print the rotation-check numbers for every diagnosed run matching a glob."""
    for d in sorted(Path(p) for p in glob.glob(pattern)):
        f = d / "diagnostics.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        if "radial_share" in r:                       # circle run
            line = (f"{d.name}\n    manifold err {r['manifold_err']:.4f}  "
                    f"angle W1 {r['angle_w1_over_floor']:.2f}x floor  radial share {r['radial_share']:.3f}")
            if "sigma_ratio" in r:
                line += f"  sigma2/sigma1 {r['sigma_ratio']:.3f}"
            print(line)
            continue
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
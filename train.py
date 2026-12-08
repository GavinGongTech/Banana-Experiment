"""Train T_theta: R^k -> R^2 so that T_theta(z), z ~ N(0, I_k), matches a target.

Banana run:   python train.py --p 2.0 --q 1.0 --k 2 --seed 0
Circle run:   python train.py --target circle --k 1 --seed 0
Quick test:   python train.py --steps 1000
"""
import argparse, json, time
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import pandas as pd
import torch

from data import SAMPLERS, log_density, manifold_error, circular_w1, to_angle
from losses import EnergyLoss, energy_distance
from model import make_T


@dataclass
class Config:
    target: str = "banana"    # "banana" or "circle" (see data.SAMPLERS)
    p: float = 2.0            # norm in the loss
    q: float = 1.0            # exponent in the loss
    c: float = 0.5            # repulsion coefficient (0.5 = proper energy score)
    k: int = 2                # latent (reference) Gaussian dimension
    width: int = 1000
    activation: str = "selu"
    n_train: int = 10_000     # size of the fixed training set
    batch: int = 1024
    lr: float = 3e-4
    cosine: int = 1           # 1 = decay lr to 0 over training (cosine), 0 = constant lr
    steps: int = 10_000
    eval_every: int = 500
    n_eval: int = 2000        # points used for evaluation metrics
    seed: int = 0             # model init + latent noise (data is fixed separately)
    out_dir: str = "results"

    @property
    def name(self):
        # banana names unchanged; other targets also record the step count
        prefix = "" if self.target == "banana" else f"{self.target}_steps{self.steps}_"
        return (f"{prefix}p{self.p}_q{self.q}_c{self.c}_k{self.k}_{self.activation}_w{self.width}"
                f"_n{self.n_train}_b{self.batch}_lr{self.lr}_cos{self.cosine}_seed{self.seed}")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(cfg):
    if cfg.target not in SAMPLERS:
        raise ValueError(f"unknown target {cfg.target!r}; choose from {list(SAMPLERS)}")
    dev = get_device()
    torch.manual_seed(cfg.seed)

    # Fixed datasets: same seeds for every run, so all runs see identical data.
    sample = SAMPLERS[cfg.target]
    train_data = sample(cfg.n_train, torch.Generator().manual_seed(1000)).to(dev)
    test_data = sample(cfg.n_eval, torch.Generator().manual_seed(2000)).to(dev)
    z_eval = torch.randn(cfg.n_eval, cfg.k, generator=torch.Generator().manual_seed(3000)).to(dev)

    T = make_T(cfg.k, cfg.width, cfg.activation).to(dev)
    loss_fn = EnergyLoss(cfg.p, cfg.q, cfg.c)
    opt = torch.optim.Adam(T.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps) if cfg.cosine else None

    # Noise floor: ED between two independent target sets (fixed metric: p=2, q=1).
    floor = energy_distance(train_data[: cfg.n_eval], test_data)
    print(f"[{cfg.name}] device {dev}, noise floor {floor:.5f}")
    if cfg.target == "circle":
        test_angles = to_angle(test_data)
        angle_floor = circular_w1(to_angle(train_data[: cfg.n_eval]), test_angles)
        print(f"angular W1 noise floor {angle_floor:.5f}")

    history, last_loss, t0 = [], float("nan"), time.time()
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            with torch.no_grad():
                y = T(z_eval)
                row = dict(step=step, train_loss=last_loss,
                           ed_test=energy_distance(test_data, y),
                           ed_train=energy_distance(train_data[: cfg.n_eval], y))
                if cfg.target == "banana":                      # banana has a 2D density
                    row["mean_logdens"] = log_density(y).mean().item()
                elif cfg.target == "circle":                    # circle has none: use these
                    row["manifold_err"] = manifold_error(y)
                    row["angle_w1"] = circular_w1(to_angle(y), test_angles)
                    row["angle_w1_over_floor"] = row["angle_w1"] / angle_floor
            row["ed_test_over_floor"] = row["ed_test"] / floor
            history.append(row)
            extra = (f" | manifold err {row['manifold_err']:.4f} | angle W1 {row['angle_w1']:.4f} "
                     f"({row['angle_w1_over_floor']:.1f}x floor)") if cfg.target == "circle" else ""
            print(f"step {step:6d} | loss {last_loss:.4f} | ED test {row['ed_test']:.5f} "
                  f"({row['ed_test_over_floor']:.1f}x floor) | ED train {row['ed_train']:.5f}"
                  f"{extra} | {time.time() - t0:.0f}s")
        if step == cfg.steps:
            break

        idx = torch.randint(0, cfg.n_train, (cfg.batch,), device=dev)
        x = train_data[idx]                                   # target minibatch
        z = torch.randn(cfg.batch, cfg.k, device=dev)         # fresh latent noise
        loss = loss_fn(x, T(z))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        last_loss = loss.item()

    # Save config, metrics, weights, and final samples.
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    pd.DataFrame(history).to_csv(out / "metrics.csv", index=False)
    torch.save(T.state_dict(), out / "model.pt")
    with torch.no_grad():
        torch.save({"z_eval": z_eval.cpu(), "y_eval": T(z_eval).cpu(), "floor": floor},
                   out / "samples.pt")
    quick_plot(T(z_eval).detach().cpu(), test_data.cpu(), out / "samples.png", cfg.name,
               target=cfg.target, lim=4.0 if cfg.target == "banana" else 1.5)
    print(f"saved to {out}")
    return T, history


def quick_plot(y, test, path, title, target="banana", lim=4.0):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    plt.scatter(test[:, 0], test[:, 1], s=2, alpha=0.3, label=f"true {target}")
    plt.scatter(y[:, 0], y[:, 1], s=2, alpha=0.3, label="T(z)")
    plt.xlim(-lim, lim); plt.ylim(-lim, lim); plt.gca().set_aspect("equal")
    plt.legend(markerscale=5); plt.title(title, fontsize=8)
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    train(Config(**vars(parser.parse_args())))
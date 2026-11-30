"""Train T_theta: R^k -> R^2 so that T_theta(z), z ~ N(0, I_k), matches the banana.

Single run:   python train.py --p 2.0 --q 1.0 --k 2 --seed 0
Quick test:   python train.py --steps 1000
"""
import argparse, json, time
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import pandas as pd
import torch

from data import sample_banana, log_density
from losses import EnergyLoss, energy_distance
from model import make_T


@dataclass
class Config:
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
        return (f"p{self.p}_q{self.q}_c{self.c}_k{self.k}_{self.activation}_w{self.width}"
                f"_n{self.n_train}_b{self.batch}_lr{self.lr}_cos{self.cosine}_seed{self.seed}")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(cfg):
    dev = get_device()
    torch.manual_seed(cfg.seed)

    # Fixed datasets: same seeds for every run, so all runs see identical data.
    train_data = sample_banana(cfg.n_train, torch.Generator().manual_seed(1000)).to(dev)
    test_data = sample_banana(cfg.n_eval, torch.Generator().manual_seed(2000)).to(dev)
    z_eval = torch.randn(cfg.n_eval, cfg.k, generator=torch.Generator().manual_seed(3000)).to(dev)

    T = make_T(cfg.k, cfg.width, cfg.activation).to(dev)
    loss_fn = EnergyLoss(cfg.p, cfg.q, cfg.c)
    opt = torch.optim.Adam(T.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps) if cfg.cosine else None

    # Noise floor: ED between two independent banana sets (fixed metric: p=2, q=1).
    floor = energy_distance(train_data[: cfg.n_eval], test_data)
    print(f"[{cfg.name}] device {dev}, noise floor {floor:.5f}")

    history, last_loss, t0 = [], float("nan"), time.time()
    for step in range(cfg.steps + 1):
        if step % cfg.eval_every == 0:
            with torch.no_grad():
                y = T(z_eval)
                row = dict(step=step, train_loss=last_loss,
                           ed_test=energy_distance(test_data, y),
                           ed_train=energy_distance(train_data[: cfg.n_eval], y),
                           mean_logdens=log_density(y).mean().item())
            row["ed_test_over_floor"] = row["ed_test"] / floor
            history.append(row)
            print(f"step {step:6d} | loss {last_loss:.4f} | ED test {row['ed_test']:.5f} "
                  f"({row['ed_test_over_floor']:.1f}x floor) | ED train {row['ed_train']:.5f} "
                  f"| {time.time() - t0:.0f}s")
        if step == cfg.steps:
            break

        idx = torch.randint(0, cfg.n_train, (cfg.batch,), device=dev)
        x = train_data[idx]                                   # banana minibatch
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
    quick_plot(T(z_eval).detach().cpu(), test_data.cpu(), out / "samples.png", cfg.name)
    print(f"saved to {out}")
    return T, history


def quick_plot(y, test, path, title):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5, 5))
    plt.scatter(test[:, 0], test[:, 1], s=2, alpha=0.3, label="true banana")
    plt.scatter(y[:, 0], y[:, 1], s=2, alpha=0.3, label="T(z)")
    plt.xlim(-4, 4); plt.ylim(-4, 4); plt.gca().set_aspect("equal")
    plt.legend(markerscale=5); plt.title(title, fontsize=8)
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    train(Config(**vars(parser.parse_args())))
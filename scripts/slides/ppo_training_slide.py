#!/usr/bin/env python3
"""Plot PPO checkpoint wins, and policy entropy when TensorBoard logs exist.

python scripts/slides/ppo_training_slide.py
python scripts/slides/ppo_training_slide.py --eval results/ppo_placement/eval/evaluations.npz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def wilson_interval(wins, games, z=1.96):
    """95% Wilson interval for win fraction; better behaved with only 30 games."""
    p = wins / games
    denominator = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denominator
    radius = z * np.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denominator
    return center - radius, center + radius


def read_entropy(path):
    """Return PPO training steps and entropy, or None if logs are unavailable."""
    if not path.exists():
        return None
    files = sorted(path.rglob("events.out.tfevents.*")) if path.is_dir() else [path]
    if not files:
        return None
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    # A run may have several event files after a restart. Use the most recent.
    event_file = max(files, key=lambda file: file.stat().st_mtime)
    event_log = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    event_log.Reload()
    tag = "train/entropy_loss"
    if tag not in event_log.Tags()["scalars"]:
        return None
    scalars = event_log.Scalars(tag)
    return np.array([point.step for point in scalars]), -np.array([point.value for point in scalars])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", type=Path,
                        default=Path("results/ppo_placement/eval/evaluations.npz"))
    parser.add_argument("--events", type=Path,
                        default=Path("results/ppo_placement/tensorboard"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/ppo_placement/slides/ppo_training_summary.png"))
    args = parser.parse_args()

    with np.load(args.eval, allow_pickle=False) as data:
        steps = np.asarray(data["timesteps"], dtype=int)
        returns = np.asarray(data["results"], dtype=float)
        lengths = np.asarray(data["ep_lengths"], dtype=int)
    if returns.ndim != 2 or returns.shape[0] != len(steps):
        raise ValueError("Expected one row of episode returns per checkpoint")
    if not np.isin(returns, [-1, 0, 1]).all():
        raise ValueError("Expected episode returns of -1, 0 or +1")

    wins = (returns == 1).sum(axis=1)
    games = returns.shape[1]
    rates = wins / games
    lo, hi = wilson_interval(wins, games)
    best = int(np.argmax(returns.mean(axis=1)))
    entropy = read_entropy(args.events)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    if entropy is None:
        fig, ax = plt.subplots(figsize=(9, 4.7), facecolor="white")
        axes = [ax]
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), facecolor="white")

    ax = axes[0]
    ax.set_facecolor("white")
    ax.fill_between(steps, lo * 100, hi * 100, color="#438E9D", alpha=0.18,
                    label="95% interval (30 games)")
    ax.plot(steps, rates * 100, color="#176B79", linewidth=2.4, marker="o",
            markersize=6, label="Checkpoint win rate")
    ax.scatter([steps[best]], [rates[best] * 100], s=165, facecolors="none",
               edgecolors="#DA8C38", linewidths=2.4, zorder=5)
    ax.annotate(f"Best observed: {wins[best]}/{games}",
                xy=(steps[best], rates[best] * 100),
                xytext=(10, 14), textcoords="offset points", color="#9D5923",
                fontsize=10, weight="bold")
    ax.set(xlabel="Placement decisions (training steps)",
           ylabel="Wins in checkpoint evaluation (%)", ylim=(0, 70),
           title="Checkpoint performance")
    ax.grid(axis="y", color="#E8EDF0")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9)

    if entropy is not None:
        ax = axes[1]
        ax.set_facecolor("white")
        ax.plot(entropy[0], entropy[1], color="#7B61A8", linewidth=2)
        ax.set(xlabel="Placement decisions (training steps)",
               ylabel="Masked policy entropy (nats)",
               title="Policy action uncertainty during training")
        ax.grid(axis="y", color="#E8EDF0")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("PPO training: two settlement choices per episode",
                 fontsize=16, weight="bold", color="#183047")
    footnote = "Checkpoint tests use 30 games each; intervals are wide."
    if entropy is not None:
        footnote += " Training entropy describes the action distribution, not a win rate."
    fig.text(0.02, 0.02, footnote, fontsize=9, color="#536477")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, facecolor="white")
    plt.close(fig)

    print(f"Saved {args.output}")
    if entropy is None:
        print("No TensorBoard entropy series found; plotted checkpoint evaluation only.")
    print(f"Best observed checkpoint: {steps[best]:,} steps, {wins[best]}/{games} wins, "
          f"mean return {returns[best].mean():+.3f}")
    print(f"Last checkpoint: {steps[-1]:,} steps, {wins[-1]}/{games} wins, "
          f"mean return {returns[-1].mean():+.3f}")
    print(f"Evaluation episode lengths: {np.unique(lengths).tolist()} placements")


if __name__ == "__main__":
    main()

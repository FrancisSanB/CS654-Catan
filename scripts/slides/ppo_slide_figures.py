"""Create presentation PNGs from the checked-in PPO checkpoint and evaluation log.

PYTHONHASHSEED=0 python scripts/ppo_slide_figures.py --seed 10018
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catan_rl.seeding import ensure_hash_seed


def plot_training(source, output):
    import matplotlib.pyplot as plt
    import numpy as np

    data = np.load(source)
    steps = data["timesteps"]
    results = data["results"]
    returns = results.mean(axis=1)
    win_rates = (results == 1).mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, returns, "o-", color="#3262dc", lw=2.5,
            label="Mean game outcome")
    for x, y, w in zip(steps, returns, win_rates):
        ax.annotate(f"{w:.0%} wins", (x, y), xytext=(0, 12),
                    textcoords="offset points", ha="center")
    ax.set(xlabel="Training environment steps", ylabel="Mean outcome (−1 to +1)",
           title="PPO checkpoint evaluation (30 games per point)")
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlim(min(steps) - 300, max(steps) + 300)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=220)
    plt.close(fig)


def positions_from_board(board):
    offsets = {
        "NORTH": (0, -1),
        "NORTHEAST": (math.sqrt(3) / 2, -.5),
        "SOUTHEAST": (math.sqrt(3) / 2, .5),
        "SOUTH": (0, 1),
        "SOUTHWEST": (-math.sqrt(3) / 2, .5),
        "NORTHWEST": (-math.sqrt(3) / 2, -.5),
    }
    positions = {}
    centers = []
    for (q, _y, r), tile in board.map.land_tiles.items():
        cx, cy = math.sqrt(3) * (q + r / 2), 1.5 * r
        centers.append((cx, cy))
        for direction, node in tile.nodes.items():
            dx, dy = offsets[direction.value]
            positions[node] = (cx + dx, cy + dy)
    return positions, centers


def plot_placement(model, seed, output):
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.patches import Polygon
    from catan_rl.envs import PlacementEnv

    env = PlacementEnv(bot="value", n_placements=2)
    try:
        obs, _ = env.reset(seed=seed)
        first, _ = model.predict(obs, action_masks=env.action_masks(),
                                 deterministic=True)
        obs, _, terminated, truncated, _ = env.step(int(first))
        if terminated or truncated:
            raise RuntimeError("Episode ended before second settlement")
        mask = env.action_masks()
        with torch.no_grad():
            tensor = torch.as_tensor(obs[None], dtype=torch.float32,
                                     device=model.device)
            dist = model.policy.get_distribution(tensor, action_masks=mask)
            probs = dist.distribution.probs[0].cpu().numpy()
        second, _ = model.predict(obs, action_masks=mask, deterministic=True)
        second = int(second)
        assert mask[second] and np.all(probs[~mask] < 1e-7)
        positions, centers = positions_from_board(env.game.state.board)
        assert len(positions) == 54

        fig, ax = plt.subplots(figsize=(8, 6))
        for cx, cy in centers:
            corners = [(cx + math.cos(math.radians(90 + 60*k)),
                        cy + math.sin(math.radians(90 + 60*k))) for k in range(6)]
            ax.add_patch(Polygon(corners, facecolor="#eef2f8",
                                 edgecolor="#cbd5e1", lw=1))
        maximum = max(probs[mask])
        for node in range(54):
            x, y = positions[node]
            if mask[node]:
                ax.scatter(x, y, s=50 + 380 * probs[node] / maximum,
                           c="#3262dc", edgecolor="white", lw=.8, zorder=3)
            else:
                ax.scatter(x, y, s=55, c="#a8afb9", edgecolor="white",
                           lw=.8, zorder=3)
        x, y = positions[second]
        ax.scatter(x, y, s=690, facecolors="none", edgecolors="#e4a22a",
                   lw=3, zorder=4)
        ax.set(title=f"PPO's second settlement, seed {seed}: node {second} "
                     f"({probs[second]:.1%})\n"
                     f"{mask.sum()} legal nodes; blue size = masked probability")
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output, dpi=220, bbox_inches="tight")
        plt.close(fig)
        return int(first), second, int(mask.sum())
    finally:
        env.close()


def plot_outcomes(summary_file, ppo_file, output):
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    summary_file = Path(summary_file)
    ppo_file = Path(ppo_file)
    output = Path(output)

    results = pd.read_csv(summary_file)
    rows = results[
        (results["red"] == "value")
        & (results["n_placements"] == 2)
        & (results["games"] == 1000)
        & (results["seed"] == 10000)
    ]

    strategies = [
        ("Random opening", "place:random:value"),
        ("DQN opening", "place:dqn:value"),
        ("PPO opening", None),
        ("Rule opening", "place:rule:value"),
        ("Value bot", "value"),
    ]

    if not ppo_file.exists():
        raise FileNotFoundError(
            f"PPO results not found: {ppo_file}. Run evaluate_ppo.py first."
        )

    ppo = json.loads(ppo_file.read_text())
    if ppo["seed_start"] != 10000 or ppo["games"] != 1000:
        raise ValueError(
            "PPO comparison requires 1,000 games at seeds 10000–10999."
        )

    labels, values, errors = [], [], []

    for label, spec in strategies:
        labels.append(label)

        if spec is None:
            win_rate = float(ppo["win_rate"])
            ci95 = float(
                ppo.get(
                    "win_ci95",
                    1.96 * np.sqrt(win_rate * (1 - win_rate) / 1000),
                )
            )
        else:
            matches = rows[rows["blue"] == spec]
            if matches.empty:
                raise ValueError(
                    f"No baseline result for {spec!r} in {summary_file}"
                )
            result = matches.iloc[-1]
            win_rate = float(result["win_rate"])
            ci95 = float(result["win_ci95"])

        values.append(win_rate)
        errors.append(ci95)

    colors = ["#AAB4C3", "#2f5bea", "#188038", "#D99A36", "#62748A"]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    ax.set_facecolor("white")

    bars = ax.bar(
        x,
        values,
        width=0.62,
        color=colors,
        edgecolor="none",
        zorder=3,
    )
    ax.errorbar(
        x,
        values,
        yerr=errors,
        fmt="none",
        ecolor="#344054",
        elinewidth=1.4,
        capsize=4,
        capthick=1.4,
        zorder=4,
    )

    ax.axhline(
        0.5,
        color="#CBD5E1",
        linewidth=1.2,
        linestyle=(0, (4, 4)),
        zorder=1,
    )

    ax.text(len(labels) - 0.52, 0.508, "50%", color="#667085", fontsize=9, ha="right")

    for bar, value, error in zip(bars, values, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + error + 0.025,
            f"{value:.1%}",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
            color="#243247",
        )

    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=10, length=0, pad=12)
    ax.tick_params(axis="y", labelsize=9, colors="#667085", length=0)
    ax.set_ylim(0, 0.65)
    ax.set_yticks(np.arange(0, 0.7, 0.1))
    ax.set_yticklabels([f"{v:.0%}" for v in np.arange(0, 0.7, 0.1)])
    ax.set_ylabel("Win rate against value bot", fontsize=11, labelpad=12)
    ax.yaxis.grid(True, color="#E9EDF2", linewidth=1, zorder=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.suptitle(
        "Opening strategy comparison",
        x=0.08,
        y=0.97,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#172B4D",
    )
    ax.set_title(
        "1,000 games per strategy  •  Seeds 10,000–10,999  •  Bars show 95% confidence intervals",
        loc="left",
        fontsize=10,
        color="#667085",
        pad=24,
    )

    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.16, top=0.78)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)

def main():
    ensure_hash_seed()
    from sb3_contrib import MaskablePPO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10018)
    parser.add_argument("--model", type=Path,
                        default=Path("results/ppo_placement/best/best_model.zip"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/ppo_placement/slides"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = MaskablePPO.load(str(args.model), device="cpu")
    first, second, count = plot_placement(
        model, args.seed, args.output_dir / "ppo_second_placement.png")
    plot_training(Path("results/ppo_placement/eval/evaluations.npz"),
                  args.output_dir / "ppo_training_eval.png")
    plot_outcomes(Path("results/eval_summary.csv"),
                  Path("results/ppo_placement/unseen_eval.json"),
                  args.output_dir / "ppo_comparison.png")
    print(f"seed={args.seed}, first={first}, second={second}, legal={count}")
    print(f"Saved PNGs in {args.output_dir}")


if __name__ == "__main__":
    main()

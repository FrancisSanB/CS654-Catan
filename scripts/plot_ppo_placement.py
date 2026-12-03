import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon
from sb3_contrib import MaskablePPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from catan_rl.envs import PlacementEnv
from catan_rl.seeding import ensure_hash_seed


def board_positions(game):
    """Match each settlement node to its position on the Catan board."""
    offsets = {
        "NORTH": (0, -1),
        "NORTHEAST": (math.sqrt(3) / 2, -0.5),
        "SOUTHEAST": (math.sqrt(3) / 2, 0.5),
        "SOUTH": (0, 1),
        "SOUTHWEST": (-math.sqrt(3) / 2, 0.5),
        "NORTHWEST": (-math.sqrt(3) / 2, -0.5),
    }
    positions = {}
    hex_centers = []

    for (q, _y, r), tile in game.state.board.map.land_tiles.items():
        cx = math.sqrt(3) * (q + r / 2)
        cy = 1.5 * r
        hex_centers.append((cx, cy))
        for direction, node_id in tile.nodes.items():
            dx, dy = offsets[direction.value]
            positions[node_id] = (cx + dx, cy + dy)

    return positions, hex_centers


def main():
    ensure_hash_seed()
    seed = 10018
    env = PlacementEnv(bot="value", n_placements=2)
    model = MaskablePPO.load(
        "results/ppo_placement/best/best_model.zip",
        device="cpu",
    )

    obs, _ = env.reset(seed=seed)

    # Advance using PPO's own first placement, then display its second choice.
    first, _ = model.predict(
        obs, action_masks=env.action_masks(), deterministic=True
    )
    obs, _, terminated, truncated, _ = env.step(int(first))
    if terminated or truncated:
        raise RuntimeError("Game ended before PPO's second placement.")

    mask = env.action_masks()
    observation = torch.as_tensor(
        obs[None, :], dtype=torch.float32, device=model.device
    )
    with torch.no_grad():
        distribution = model.policy.get_distribution(
            observation, action_masks=mask
        )
        probabilities = distribution.distribution.probs[0].cpu().numpy()

    chosen, _ = model.predict(
        obs, action_masks=mask, deterministic=True
    )
    chosen = int(chosen)
    positions, centers = board_positions(env.game)
    assert len(positions) == 54
    assert mask[chosen]

    fig, ax = plt.subplots(figsize=(9, 7), facecolor="white")

    # Light hex outlines provide the board context.
    for cx, cy in centers:
        corners = [
            (
                cx + math.cos(math.radians(90 + 60 * k)),
                cy + math.sin(math.radians(90 + 60 * k)),
            )
            for k in range(6)
        ]
        ax.add_patch(
            Polygon(corners, closed=True, facecolor="#f2f5f9",
                    edgecolor="#cbd5e1", linewidth=1.1)
        )

    largest = probabilities[mask].max()
    for node in range(54):
        x, y = positions[node]
        if mask[node]:
            size = 55 + 430 * probabilities[node] / largest
            ax.scatter(x, y, s=size, color="#188038",
                       edgecolor="white", linewidth=0.9, zorder=3)
        else:
            ax.scatter(x, y, s=60, color="#a8afb9",
                       edgecolor="white", linewidth=0.7, zorder=3)

    x, y = positions[chosen]
    ax.scatter(x, y, s=690, facecolors="none",
               edgecolors="#e4a22a", linewidth=3.5, zorder=4)
    ax.annotate(
        f"PPO pick: node {chosen}\n{probabilities[chosen]:.1%}",
        (x, y), xytext=(12, -24), textcoords="offset points",
        fontsize=10, weight="bold", color="#182b50",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.9),
        zorder=5,
    )

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.set_title(
        f"BLUE's second settlement · seed {seed}\n"
        f"{mask.sum()} legal nodes · circle size = masked PPO probability",
        fontsize=13, weight="bold", pad=16,
    )
    fig.tight_layout()
    output = Path("results/ppo_placement/ppo_board_seed_10018.png")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    print(f"First PPO placement: node {int(first)}")
    print(f"Second PPO placement: node {chosen}")
    print(f"Legal nodes: {mask.sum()} / 54")
    print(f"Saved: {output}")
    env.close()


if __name__ == "__main__":
    main()
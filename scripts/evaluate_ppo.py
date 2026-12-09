"""Held-out, seeded PPO placement evaluation against the value bot.

Run from the repository root with PYTHONHASHSEED=0:
  python scripts/evaluate_ppo.py --games 1000
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catan_rl.seeding import ensure_hash_seed


def evaluate_model(model, model_path, games, start_seed, output):
    import numpy as np
    from catan_rl.bots import node_pips
    from catan_rl.envs import PlacementEnv

    env = PlacementEnv(bot="value", n_placements=2)
    rows = []
    try:
        for seed in range(start_seed, start_seed + games):
            obs, _ = env.reset(seed=seed)
            nodes = []
            while True:
                mask = env.action_masks()
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = int(action)
                if not mask[action]:
                    raise AssertionError(f"Illegal action {action} at seed {seed}")
                nodes.append(action)
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            board = env.game.state.board.map
            resources = set().union(*(board.node_production[n] for n in nodes))
            rows.append({
                "seed": seed, "first_node": nodes[0], "second_node": nodes[1],
                "win": info["win"], "loss": info["loss"],
                "reward": reward, "vp": info["vp"], "opp_vp": info["opp_vp"],
                "turns": info["turns"], "first_pips": node_pips(board, nodes[0]),
                "open_pips": sum(node_pips(board, n) for n in nodes),
                "open_resources": len(resources),
            })
            if len(rows) % 100 == 0:
                print(f"Evaluated {len(rows)}/{games} games", flush=True)
    finally:
        env.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    win_rate = float(np.mean([r["win"] for r in rows]))
    summary = {
        "model": str(model_path), "seed_start": start_seed, "games": games,
        "win_rate": win_rate,
        "win_ci95": float(1.96 * np.sqrt(win_rate * (1 - win_rate) / games)),
        "avg_vp": float(np.mean([r["vp"] for r in rows])),
        "first_pips": float(np.mean([r["first_pips"] for r in rows])),
        "open_pips": float(np.mean([r["open_pips"] for r in rows])),
        "open_resources": float(np.mean([r["open_resources"] for r in rows])),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    ensure_hash_seed()
    from sb3_contrib import MaskablePPO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path("results/ppo_placement/best/best_model.zip"))
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--out", type=Path,
                        default=Path("results/ppo_placement/unseen_eval.csv"))
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    model = MaskablePPO.load(str(args.model), device="cpu")
    evaluate_model(model, args.model, args.games, args.seed, args.out)


if __name__ == "__main__":
    main()

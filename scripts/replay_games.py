#!/usr/bin/env python3
"""Play the same seeded board with each placement agent and send the games to the
Catanatron web UI so you can watch the replays.

Every agent plays BLUE against the same RED bot on the same board (seed),
Only the opening settlements differ:
    ppo, dqn, rule, random, value   

Needs the web UI running and
catanatron[web] installed. Examples:

    python scripts/replay_games.py                      # board 10000, all agents
    python scripts/replay_games.py --seeds 10000 10001  # two boards
    python scripts/replay_games.py --agents ppo rule    # only some agents
    python scripts/replay_games.py --no-web             # just print results, no UI
"""
import argparse
import csv
import os
import random
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catan_rl.seeding import ensure_hash_seed  

AGENTS = ("ppo", "dqn", "rule", "random", "value")
DEFAULT_PPO = ROOT / "results" / "ppo_placement" / "best" / "best_model.zip"
DEFAULT_DQN = ROOT / "results" / "models" / "dqn.pt"

_PPO = None


def ppo_placement(game, color, node_ids):
    """Same signature as rule_based_placement, so it plugs into PlacementPlayer."""
    import numpy as np
    from catanatron.models.map import NUM_NODES
    from catan_rl.envs import node_table, placement_observation

    obs = placement_observation(game, color, node_table(game.state.board.map))
    mask = np.zeros(NUM_NODES, dtype=bool)
    mask[list(node_ids)] = True
    action, _ = _PPO.predict(obs, action_masks=mask, deterministic=True)
    return int(action)


def make_blue(agent, color):
    from catanatron.players.value import ValueFunctionPlayer
    from catan_rl.bots import PlacementPlayer
    from catan_rl.evaluate import make_player

    if agent == "ppo":
        return PlacementPlayer(color, ValueFunctionPlayer(color), ppo_placement)
    if agent == "value":
        return make_player("value", color)
    return make_player(f"place:{agent}:value", color)


def web_safe(game):
    from catanatron.players.value import ValueFunctionPlayer

    for player in game.state.players:
        player.registry_key = "F"
        player.params = ValueFunctionPlayer.Params()


def play(agent, seed, opponent, web):
    from catanatron.game import Game
    from catanatron.models.map import build_map
    from catanatron.models.player import Color
    from catan_rl.envs import game_stats
    from catan_rl.evaluate import make_player, opening_stats

    blue = make_blue(agent, Color.BLUE)
    red = make_player(opponent, Color.RED)

    # same ascatan_rl.evaluate.play_game, so board seed matches the evaluation
    random.seed(seed)
    game = Game([blue, red], seed=seed, catan_map=build_map("BASE"))

    if web:
        from catanatron.web.models import database_session, upsert_game_state
        from catanatron.web.utils import ensure_link

        web_safe(game)
        # save the starting position first, so the replay starts at the end
        with database_session() as session:
            upsert_game_state(game, session)

    game.play()

    row = {"agent": agent, "seed": seed, **game_stats(game, Color.BLUE), **opening_stats(game, Color.BLUE)}
    row["winner"] = game.winning_color().value if game.winning_color() else "none (turn limit)"
    row["replay"] = ensure_link(game, get_replay_link=True) if web else ""
    return row


def main():
    ensure_hash_seed()

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[10_000],
                   help="boards to play (evaluation game i uses seed 10000 + i)")
    p.add_argument("--agents", nargs="+", choices=AGENTS, default=list(AGENTS))
    p.add_argument("--opponent", default="value", choices=("value", "random"), help="RED bot")
    p.add_argument("--ppo-model", default=str(DEFAULT_PPO))
    p.add_argument("--dqn-model", default=str(DEFAULT_DQN))
    p.add_argument("--no-web", action="store_true", help="don't save to the web UI, just print results")
    p.add_argument("--no-browser", action="store_true", help="save to the web UI but don't open tabs")
    args = p.parse_args()

    if "ppo" in args.agents:
        global _PPO
        from sb3_contrib import MaskablePPO
        _PPO = MaskablePPO.load(args.ppo_model, device="cpu")
    if "dqn" in args.agents:
        os.environ["DQN_CKPT"] = args.dqn_model  # read by catan_rl.dqn.dqn_placement

    web = not args.no_web
    # The docker compose database. "+psycopg2" is needed because SQLAlchemy 2.1 otherwise
    # looks for the psycopg (v3) driver, which catanatron[web] doesn't install.
    os.environ.setdefault("DATABASE_URL",
                          "postgresql+psycopg2://catanatron:victorypoint@127.0.0.1:5432/catanatron_db")
    rows = []
    for seed in args.seeds:
        for agent in args.agents:
            row = play(agent, seed, args.opponent, web)
            rows.append(row)
            print(f"seed {seed}  {agent:<6}  opening nodes {row['first_node']:>2},{row['second_node']:>2}  "
                  f"pips {row['open_pips']:>4.0f}  BLUE {row['vp']} VP vs RED {row['opp_vp']} VP  "
                  f"winner {row['winner']}  {row['replay']}")
            if web and not args.no_browser:
                webbrowser.open(row["replay"])

    out = ROOT / "results" / "games" / "replay_links.csv"  
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()

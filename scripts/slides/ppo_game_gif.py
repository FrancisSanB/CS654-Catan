#!/usr/bin/env python3
"""Animate every action in a seeded PPO-opening versus value-bot game.

Run from the repository root:
  python scripts/slides/ppo_game_gif.py --seed 10000

BLUE's first two settlement choices use the PPO checkpoint. Both players use
the Catanatron value bot for all other decisions, matching PlacementEnv.
Requires Pillow (python -m pip install Pillow) and the project's requirements.
"""

import argparse
import os
import random
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from catan_rl.seeding import ensure_hash_seed  # noqa: E402


def action_label(action):
    kind = action.action_type.name.replace("_", " ").title()
    if action.value is None:
        return kind
    value = str(action.value).replace("Color.", "")
    if action.action_type.name == "BUILD_SETTLEMENT":
        return f"Build settlement at node {value}"
    if action.action_type.name == "BUILD_CITY":
        return f"Build city at node {value}"
    if action.action_type.name == "BUILD_ROAD":
        return f"Build road {value}"
    return f"{kind}: {value[:66]}{'…' if len(value) > 66 else ''}"


def make_frame(renderer, game, history, step, width, font, bold):
    from PIL import Image, ImageDraw

    board = Image.fromarray(renderer.render(game)).convert("RGB")
    height = round(board.height * width / board.width)
    board = board.resize((width, height), Image.Resampling.LANCZOS)
    panel_height = 150
    frame = Image.new("RGB", (width, height + panel_height), "#102235")
    frame.paste(board, (0, 0))
    draw = ImageDraw.Draw(frame)
    draw.text((18, height + 10),
              f"BOARD SEED {game.seed}    •    TURN {game.state.num_turns}    •    ACTION {step}",
              fill="#B9C8D8", font=font)
    for i, (color, label) in enumerate(history):
        y = height + 41 + i * 32
        draw.rounded_rectangle((16, y, 84, y + 26), radius=5,
                               fill="#3269C6" if color == "BLUE" else "#B94242")
        draw.text((24, y + 4), color, fill="white", font=font)
        draw.text((98, y + 3), label, fill="white", font=bold if i == len(history) - 1 else font)
    # Palette frames substantially reduce GIF size without changing the game state.
    return frame.quantize(colors=128, method=Image.Quantize.FASTOCTREE)


def main():
    ensure_hash_seed()
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from PIL import ImageFont
    import numpy as np
    from sb3_contrib import MaskablePPO
    from catanatron.game import Game, TURNS_LIMIT
    from catanatron.models.map import NUM_NODES, build_map
    from catanatron.models.player import Color
    from catanatron.players.value import ValueFunctionPlayer
    from catanatron.gym.envs.pygame_renderer import PygameRenderer
    from catan_rl.bots import is_initial_settlement, settlements_placed
    from catan_rl.envs import node_table, placement_observation
    from catan_rl.envs import game_stats

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--model", type=Path,
                        default=Path("results/ppo_placement/best/best_model.zip"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/ppo_placement/slides/ppo_vs_value_seed_10000.gif"))
    parser.add_argument("--width", type=int, default=720, help="GIF width in pixels")
    parser.add_argument("--duration", type=int, default=160,
                        help="Milliseconds per action frame")
    args = parser.parse_args()
    if not args.model.exists():
        parser.error(f"PPO checkpoint not found: {args.model}")
    if args.width < 500 or args.duration < 20:
        parser.error("--width must be at least 500 and --duration at least 20")

    random.seed(args.seed)
    catan_map = build_map("BASE")
    game = Game([ValueFunctionPlayer(Color.BLUE), ValueFunctionPlayer(Color.RED)],
                seed=args.seed, catan_map=catan_map)
    model = MaskablePPO.load(str(args.model))
    table = node_table(catan_map)
    renderer = PygameRenderer()

    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"  # macOS
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default()
    bold = ImageFont.truetype(font_path, 16) if Path(font_path).exists() else font

    history = deque(maxlen=3)
    frames = []
    try:
        history.append(("BLUE", "BLUE: PPO chooses two opening settlements; RED: value bot"))
        frames.append(make_frame(renderer, game, history, 0, args.width, font, bold))
        step = 0
        while game.winning_color() is None and game.state.num_turns < TURNS_LIMIT:
            if (game.state.current_color() == Color.BLUE
                    and is_initial_settlement(game, game.playable_actions)
                    and settlements_placed(game, Color.BLUE) < 2):
                obs = placement_observation(game, Color.BLUE, table)
                legal = set(game.state.board.buildable_node_ids(
                    Color.BLUE, initial_build_phase=True))
                mask = np.zeros(NUM_NODES, dtype=bool)
                mask[list(legal)] = True
                choice, _ = model.predict(obs, action_masks=mask, deterministic=True)
                node = int(choice)
                action = next(a for a in game.playable_actions if a.value == node)
                game.execute(action)
                label = f"PPO: {action_label(action)}"
            else:
                record = game.play_tick()
                action = record.action
                if action.action_type.name == "ROLL" and record.result:
                    dice = record.result
                    label = f"Roll: {dice[0]} + {dice[1]} = {sum(dice)}"
                else:
                    label = action_label(action)

            step += 1
            color = "BLUE" if action.color == Color.BLUE else "RED"
            history.append((color, label))
            frames.append(make_frame(renderer, game, history, step, args.width, font, bold))
            if step % 100 == 0:
                print(f"Rendered {step} actions", flush=True)

        winner = game.winning_color()
        result = "DRAW" if winner is None else f"{winner.name} WINS"
        stats = game_stats(game, Color.BLUE)
        history.append(("BLUE", f"{result}  •  BLUE {stats['vp']} VP  •  RED {stats['opp_vp']} VP"))
        frames.append(make_frame(renderer, game, history, step, args.width, font, bold))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(args.output, save_all=True, append_images=frames[1:],
                       duration=[800] + [args.duration] * step + [1500],
                       loop=0, optimize=True, disposal=2)
        print(f"Saved {args.output} ({step} actions; {result})")
    finally:
        renderer.close()


if __name__ == "__main__":
    main()

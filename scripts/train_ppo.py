import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from catan_rl.seeding import ensure_hash_seed


def main():
    ensure_hash_seed()

    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
    from stable_baselines3.common.monitor import Monitor

    from catan_rl.envs import PlacementEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--placements", type=int, choices=(1, 2), default=2)
    parser.add_argument("--bot", choices=("random", "value"), default="value")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output = Path("results/ppo_placement")
    output.mkdir(parents=True, exist_ok=True)

    def make_env():
        return Monitor(
            PlacementEnv(bot=args.bot, n_placements=args.placements)
        )

    train_env = make_env()
    eval_env = make_env()

    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=64,
        gamma=1.0,
        seed=args.seed,
        verbose=1,
        tensorboard_log=str(output / "tensorboard"),
    )

    callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=str(output / "best"),
        log_path=str(output / "eval"),
        eval_freq=2_000,
        n_eval_episodes=30,
        deterministic=True,
    )

    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(str(output / "final_model"))
    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
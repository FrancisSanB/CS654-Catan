"""Checks that the saved PPO policy can act legally in the real placement env."""
from pathlib import Path

import numpy as np
import pytest
from sb3_contrib import MaskablePPO

from catan_rl.envs import PlacementEnv


@pytest.fixture(scope="module")
def model():
    checkpoint = Path("results/ppo_placement/best/best_model.zip")
    return MaskablePPO.load(str(checkpoint), device="cpu")


@pytest.mark.parametrize("seed", [10000, 10018, 10042])
def test_ppo_two_legal_choices_and_terminal_reward(model, seed):
    env = PlacementEnv(bot="value", n_placements=2)
    try:
        observation, _ = env.reset(seed=seed)
        for turn in range(2):
            mask = env.action_masks()
            assert mask.shape == (54,) and mask.any()
            if turn == 1:
                assert (~mask).any()
            action, _ = model.predict(observation, action_masks=mask,
                                      deterministic=True)
            assert bool(mask[int(action)])
            observation, reward, terminated, truncated, info = env.step(int(action))
            if turn == 0:
                assert not (terminated or truncated)
            else:
                assert terminated or truncated
                assert reward == info["win"] - info["loss"]
    finally:
        env.close()

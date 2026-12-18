import gymnasium as gym
import numpy as np

from main.fight import SFighterCustomWrapper


class NextFight(gym.Env):
    def step(self, action):
        info = dict(stage=1, agent_hp=176, enemy_hp=176)
        return np.zeros((224, 256, 3), np.uint8), 0, False, False, info


def test_next_match_requires_two_new_wins():
    player = SFighterCustomWrapper(NextFight())
    player._match_decided = True
    player.agent_wins = 2
    player.advance_to_next_match(max_steps=1)
    assert player.agent_wins == player.enemy_wins == 0
    assert not player._match_decided

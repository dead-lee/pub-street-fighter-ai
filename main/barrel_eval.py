"""按存档回放木桶关。python -m main.barrel_eval --mode ram"""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from main.barrel_ram import PERFECT, SLOTS
from main.env_utils import make_barrel_env, validate_rom
from main.saves import barrel_state_paths
from main.stages import BONUS_BARREL


class RoundLog(gym.Wrapper):
    """每个模拟器帧采样，避免跨帧动作或换关清零漏掉结算。"""

    def reset(self, **kwargs):
        self.frames = 0
        self.perfect = False
        self.spawns = []
        self.previous = [0] * len(SLOTS)
        return self.env.reset(**kwargs)

    def step(self, action):
        result = self.env.step(action)
        self.frames += 1
        if result[-1]["stage"] == BONUS_BARREL:
            ram = self.unwrapped.get_ram()
            self.perfect |= int(ram[PERFECT]) == 1
            for index, slot in enumerate(SLOTS):
                phase = int(ram[slot + 2])
                if phase == 2 and self.previous[index] != 2:
                    self.spawns.append(self.frames)
                self.previous[index] = phase
        return result


def evaluate(env, path, mode):
    player = env.env
    log = player.env
    player.ram_rule = mode == "ram"
    player._barrel_library = [path.read_bytes()]
    player._barrel_paths = [str(path)]
    _, info = env.reset()
    start = info["score"]
    if info["stage"] != BONUS_BARREL:
        raise ValueError(f"Not a barrel state: {path}")
    player.begin_live()
    while log.frames < 6000:
        if mode in ("idle", "walk"):
            keys = np.zeros(12, dtype=np.int8)
            if mode == "walk":
                keys[7 if log.frames % 200 < 100 else 6] = 1
            *_, info = log.step(keys)
        else:
            *_, info = env.step(player.rule_action())
        if info["stage"] != BONUS_BARREL:
            print(path.name, mode, info["score"] - start, "perfect", log.perfect,
                  "spawns", log.spawns, flush=True)
            return log.perfect
    raise RuntimeError(f"Stage timeout: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ram", "vision", "idle", "walk"), required=True)
    parser.add_argument("states", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    validate_rom()
    env = make_barrel_env()()
    env.env.env = RoundLog(env.env.env)
    try:
        paths = args.states or list(map(Path, barrel_state_paths(False)))
        results = [evaluate(env, path, args.mode) for path in paths]
        print(f"Perfect: {sum(results)}/{len(results)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

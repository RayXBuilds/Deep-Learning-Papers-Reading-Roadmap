"""Enumerate action returns before and after the 2013 DQN reward transform."""
import json
from hashlib import sha256
from pathlib import Path


def discounted(rewards, gamma, clip):
    value = 0
    for reward in reversed(rewards):
        if clip:
            reward = (reward > 0) - (reward < 0)
        value = reward + gamma * value
    return value


def evaluate(wins, gamma, clip):
    # Eight equally likely terminal outcomes, with four points on a win.
    chances = [4] * wins + [0] * (8 - wins)
    lottery = sum(discounted([r], gamma, clip) for r in chances) / len(chances)
    delayed = discounted([0, 1], gamma, clip)
    best = max(lottery, delayed)
    return {"lottery": lottery, "delayed": delayed,
            "greedy_actions": [name for name, value in (("lottery", lottery), ("delayed", delayed))
                               if value == best]}


def measure():
    gamma = 0.75
    rows = [{"wins_of_eight": wins, "raw": evaluate(wins, gamma, False),
             "clipped": evaluate(wins, gamma, True)} for wins in (1, 2, 6, 7)]
    return {"discount": gamma, "win_reward": 4, "runs": rows,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))

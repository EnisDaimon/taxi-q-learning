"""Shared evaluation loop, so that every agent is measured the same way."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

# Reserved for evaluation. Training must not use these seeds.
TEST_SEEDS = range(1_000_000, 1_001_000)


@dataclass
class EvaluationResult:
    returns: np.ndarray
    steps: np.ndarray
    successes: np.ndarray

    def summary(self) -> dict[str, float]:
        return {
            "episodes": len(self.returns),
            "mean_return": float(self.returns.mean()),
            "std_return": float(self.returns.std(ddof=1)),
            "mean_steps": float(self.steps.mean()),
            "success_rate": float(self.successes.mean()),
        }


def evaluate(policy: Callable[[int], int], seeds: Iterable[int]) -> EvaluationResult:
    """Run one episode per seed; the policy maps a state to an action."""
    env = gym.make("Taxi-v3")
    returns, steps, successes = [], [], []
    for seed in seeds:
        state, _ = env.reset(seed=seed)
        total_reward, step_count = 0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            state, reward, terminated, truncated, _ = env.step(policy(state))
            total_reward += reward
            step_count += 1
        returns.append(total_reward)
        steps.append(step_count)
        successes.append(terminated)  # truncated only means time ran out
    env.close()
    return EvaluationResult(np.array(returns), np.array(steps), np.array(successes))

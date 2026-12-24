"""Inspect Taxi-v3: state encoding, actions, rewards and reachable states."""

from collections import Counter, deque

import gymnasium as gym
import numpy as np

ACTIONS = ["south", "north", "east", "west", "pickup", "dropoff"]
LOCATIONS = ["Red", "Green", "Yellow", "Blue", "in taxi"]


def reachable_states(transitions: dict, starts: list[int]) -> set[int]:
    """Return every state reachable from the given start states."""
    seen = set(starts)
    queue = deque(starts)
    while queue:
        state = queue.popleft()
        for outcomes in transitions[state].values():
            for _, next_state, _, terminated in outcomes:
                if next_state not in seen:
                    seen.add(next_state)
                    if not terminated:  # the episode ends here
                        queue.append(next_state)
    return seen


def main() -> None:
    env = gym.make("Taxi-v3", render_mode="ansi")
    taxi = env.unwrapped
    transitions = taxi.P

    print(f"States: {env.observation_space.n}, actions: {env.action_space.n}")
    print(f"Step limit: {env.spec.max_episode_steps}")

    starts = np.flatnonzero(taxi.initial_state_distrib).tolist()
    reachable = reachable_states(transitions, starts)
    print(f"Start states: {len(starts)}, reachable states: {len(reachable)}")

    outcomes = [
        (ACTIONS[action], int(reward), terminated)
        for by_action in transitions.values()
        for action, results in by_action.items()
        for _, _, reward, terminated in results
    ]
    deterministic = all(
        len(results) == 1
        for by_action in transitions.values()
        for results in by_action.values()
    )
    print(f"Deterministic: {deterministic}")

    print("\nTransitions by (action, reward, terminated):")
    for (action, reward, terminated), count in sorted(Counter(outcomes).items()):
        print(f"  {action:8} {reward:+4d}  terminated={terminated!s:5}  {count}")

    state, info = env.reset(seed=0)
    row, col, passenger, destination = taxi.decode(state)
    print(f"\nExample state {state}: taxi=({row}, {col}), "
          f"passenger={LOCATIONS[passenger]}, destination={LOCATIONS[destination]}")
    print(env.render())
    for action, name in enumerate(ACTIONS):
        _, next_state, reward, _ = transitions[state][action][0]
        print(f"  {name:8} -> state {next_state:3d}, reward {reward:+d}, "
              f"mask {info['action_mask'][action]}")
    env.close()


if __name__ == "__main__":
    main()

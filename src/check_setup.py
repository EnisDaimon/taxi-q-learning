"""Verify that the installed packages can create and render Taxi-v3."""

import platform

import gymnasium as gym
import matplotlib
import numpy as np


def main() -> None:
    print(f"Python     {platform.python_version()}")
    print(f"Gymnasium  {gym.__version__}")
    print(f"NumPy      {np.__version__}")
    print(f"Matplotlib {matplotlib.__version__}")

    env = gym.make("Taxi-v3", render_mode="rgb_array")
    try:
        state, _ = env.reset(seed=0)
        frame = env.render()
        print(f"Taxi-v3    OK (initial state {state}, frame {frame.shape})")
    finally:
        env.close()


if __name__ == "__main__":
    main()

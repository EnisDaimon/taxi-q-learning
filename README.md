# Taxi Q-Learning

Tabular Q-learning on Gymnasium's `Taxi-v3`, compared with a random agent and
the optimal solution found by breadth-first search (BFS).

> **Status:** work in progress. Results will be added once the experiments are run.

## Setup

Developed with Python 3.13.

```bash
git clone https://github.com/EnisDaimon/taxi-q-learning.git
cd taxi-q-learning
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/check_setup.py
```

Gymnasium is pinned to 1.2.3, the last release that includes `Taxi-v3`.
Version 1.3.0 replaced it with `Taxi-v4`.

## Project structure

```text
src/              Source code
results/          Metrics (JSON), plots and GIFs
requirements.txt  Pinned dependencies
```

## Roadmap

- [x] Project setup
- [x] Environment exploration and random baseline
- [ ] Q-learning agent and training loop
- [ ] Hyperparameter comparison (at least 5 seeds per setting)
- [ ] Learning curves
- [ ] Greedy evaluation on 1,000 episodes with unseen seeds
- [ ] Comparison: random agent, Q-learning, BFS
- [ ] Final results and agent GIF

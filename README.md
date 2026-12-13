# F1TENTH RL — Deep RL for Autonomous Racing

[![CI](https://github.com/polagoni-m/f1tenth-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/f1tenth-rl/actions/workflows/ci.yml)

> Empirical comparison of PPO and SAC against two classical baselines (a pure-pursuit-style lookahead controller and a reactive LiDAR controller) on the F1TENTH Gym simulator.

**Course:** CS 5180 — Reinforcement Learning & Sequential Decision Making (Spring 2026, Northeastern University)
**Authors:** Mayank Goud Polagoni · Kushwanth Vellanki

---

## Highlights

| Metric | Value |
|---|---|
| Best mean reward (SAC) | **0.289** |
| Best mean speed (SAC) | **2.89 m/s** |
| Peak instantaneous speed (SAC) | **2.97 m/s** |
| SAC mean reward vs. best classical baseline (pure pursuit, 0.196) | **1.48×** |
| SAC mean reward vs. reactive LiDAR baseline (0.153) | **1.89×** |
| SAC training timesteps | 50,000 |

---

## What this project does

This is an end-to-end study of how **on-policy** vs **off-policy** deep reinforcement learning performs when learning to race a 1/10-scale autonomous car in the F1TENTH Gym simulator. We compare **PPO** (on-policy) and **SAC** (off-policy with entropy regularization), both from Stable-Baselines3, against two classical hand-designed controllers: a **pure-pursuit-style lookahead controller** (steers toward a lookahead point in the direction of the widest LiDAR gap) and a **reactive LiDAR controller** (steers on the left/right LiDAR sector difference).

Each controller is evaluated on one deterministic 1,000-step episode from the same start pose, logging per-step reward and speed (`plots/*.npy`). None of the four episodes has a collision.

The headline finding: **off-policy SAC outperforms both classical baselines and PPO.** SAC's mean reward is 1.48× the pure-pursuit baseline and 1.89× the reactive baseline. PPO, trained for 20,000 timesteps, has the lowest mean reward of the four controllers (0.138), below both classical baselines.

---

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  F1TENTH Gym    │ ──▶ │  Env Wrapper    │ ──▶ │  RL Agent       │
│  (simulator)    │     │  (state, action │     │  PPO / SAC      │
│  Ackermann +    │     │   reward fns)   │     │  (SB3)          │
│  2D LiDAR       │     └─────────────────┘     └─────────────────┘
└─────────────────┘             │                       │
                                ▼                       ▼
                        ┌─────────────────┐     ┌─────────────────┐
                        │  Classical      │     │  Trained Policy │
                        │  baselines      │     │  + evaluation   │
                        └─────────────────┘     └─────────────────┘
```

**State representation (111-dimensional):**
- 108 downsampled LiDAR beams (from 1080 raw, spanning 270°)
- 3 ego-motion features: `vx`, `vy`, `ωz`

**Action space (continuous, 2D):**
- Steering angle δ ∈ [−0.4, +0.4] rad
- Speed u ∈ [0.0, 3.0] m/s

**Reward:**
```
r(s, a) = 0.1 · vx − 10.0 · 𝟙[collision]
```
A collision ends the episode.

---

## Results

One deterministic 1,000-step evaluation episode per controller, no collisions (from `plots/*.npy`; `src/compare_all.py` prints this summary):

| Controller | Mean Reward | Mean Speed | Peak Speed |
|---|---|---|---|
| Reactive LiDAR | 0.153 | 1.534 m/s | 1.98 m/s |
| Pure Pursuit (lookahead) | 0.196 | 1.958 m/s | 2.00 m/s |
| **PPO** | 0.138 | 1.376 m/s | 1.49 m/s |
| **SAC** | **0.289** | **2.891 m/s** | **2.97 m/s** |

SAC has the highest mean reward: 1.48× pure pursuit (0.289 / 0.196) and 1.89× the reactive baseline (0.289 / 0.153). PPO is below both classical baselines.

Trajectory, reward, speed and steering plots for each controller are in `plots/`. See `report/Final_Project_Report.pdf` for the write-up.

---

## Repository layout

```
f1tenth-rl/
├── src/                      # Training, evaluation, and baseline scripts
│   ├── train_ppo.py          # PPO training (Stable-Baselines3)
│   ├── train_sac.py          # SAC training
│   ├── evaluate_and_plot_*.py  # Per-controller eval + plotting
│   ├── compare_all.py        # Cross-algorithm comparison
│   ├── pure_pursuit_baseline.py  # Pure Pursuit controller
│   ├── baseline_reactive.py  # Reactive LiDAR heuristic
│   ├── f110_wrapper.py       # F1TENTH wrapper: 111-D state, reward, termination
│   └── f110_sb3_env.py       # Stable-Baselines3-compatible env
├── plots/                    # Evaluation figures and per-step logs (*.npy)
├── models/                   # Trained PPO and SAC checkpoints
├── tests/                    # pytest suite (runs without the simulator)
└── report/
    ├── Final_Project_Report.pdf
    └── Poster_Presentation.pdf
```

---

## Running the code

### Prerequisites

```bash
pip install stable-baselines3 gymnasium numpy matplotlib torch
```

You also need the **F1TENTH Gym** simulator (not included — it's a separate library by O'Kelly et al.):

```bash
git clone https://github.com/f1tenth/f1tenth_gym
cd f1tenth_gym
pip install -e .
```

### Training

```bash
cd src
python train_sac.py    # 50,000 timesteps
python train_ppo.py    # 20,000 timesteps
```

Trained models are saved to `models/`.

### Evaluation

```bash
cd src
python evaluate_and_plot_sac.py    # Evaluates SAC, saves plots and per-step logs
python evaluate_and_plot_ppo.py    # Same for PPO
python compare_all.py              # Prints mean/max reward and speed for all four controllers
```

### Running the classical baselines

```bash
cd src
python pure_pursuit_baseline.py       # Lookahead controller: evaluates, saves plots and logs
python evaluate_and_plot_baseline.py  # Reactive LiDAR controller: evaluates, saves plots and logs
```

---

## Hyperparameters

| Parameter | PPO | SAC |
|---|---|---|
| Learning rate | 3e-4 | 3e-4 |
| Discount γ | 0.99 | 0.99 |
| Batch size | 64 | 256 |
| Buffer size | — | 100K |
| Timesteps | 20K | 50K |
| Network | MLP | MLP |

---

## Tests

```bash
pip install -r requirements-dev.txt   # CPU-only PyTorch
pytest                                # run from the repository root
```

The suite runs on CPU in under a minute and does not need the F1TENTH Gym
simulator: `tests/fake_f110.py` stands in for it with the same reset/step API and
observation keys (a kinematic bicycle in a straight corridor with a 1080-beam,
270° LiDAR). The tests check this repo's code around the simulator; they do not
re-validate the simulator's vehicle dynamics or the racing results.

- `tests/test_wrapper.py`: LiDAR downsampling (1080 → 108 beams), the 111-D state, the reward `0.1·vx − 10·collision`, and termination
- `tests/test_sb3_env.py`: Gymnasium API, action/observation spaces, and actions reaching the simulator in physical units
- `tests/test_baselines.py`: the reactive LiDAR policy and the lookahead controller (steering direction, clipping, speed schedules)
- `tests/test_policies.py`: loads the committed PPO and SAC checkpoints in `models/` and checks network shapes, action bounds, and short deterministic rollouts
- `tests/test_results.py`: checks the logged evaluation arrays in `plots/*.npy` against the reward function and the mean reward/speed in the results table

CI (GitHub Actions) runs `ruff` (error-level rules only) and `pytest` on Python 3.10.

---

## References

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms*.
- Haarnoja et al. (2018). *Soft Actor-Critic*.
- O'Kelly et al. *F1TENTH: An open-source benchmark for autonomous racing*.
- Coulter (1992). *Pure Pursuit Path Tracking Algorithm*.

---

## Author

**Mayank Goud Polagoni**
M.S. Robotics, Northeastern University
[mayankpolagoni.space](https://mayankpolagoni.space) · [linkedin.com/in/mayank-goud](https://linkedin.com/in/mayank-goud) · polagoni.m@northeastern.edu

Co-author: **Kushwanth Vellanki** (vellanki.ku@northeastern.edu)

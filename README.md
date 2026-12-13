# F1TENTH RL — Deep RL for Autonomous Racing

[![CI](https://github.com/polagoni-m/f1tenth-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/f1tenth-rl/actions/workflows/ci.yml)

> Systematic empirical comparison of PPO, SAC, and TD3 against classical baselines (Pure Pursuit, reactive LiDAR) on the F1TENTH Gym simulator.

**Course:** CS 5180 — Reinforcement Learning & Sequential Decision Making (Spring 2026, Northeastern University)
**Authors:** Mayank Goud Polagoni · Kushwanth Vellanki

---

## Highlights

| Metric | Value |
|---|---|
| SAC mean reward | **0.289** |
| SAC mean speed | **2.89 m/s** |
| Peak instantaneous speed (TD3) | **3.0 m/s** (report §6.3) |
| Reward gain over classical baselines (SAC) | **~1.5×** vs. Pure Pursuit / **~1.9×** vs. reactive (mean reward 0.289 vs. 0.196 / 0.153) |
| Episode timesteps used (off-policy) | 50,000 |

---

## What this project does

This is an end-to-end study of how **on-policy** vs **off-policy** deep reinforcement learning algorithms perform when learning to race a 1/10-scale autonomous car in the F1TENTH Gym simulator. We compare three modern deep RL methods — **PPO** (on-policy), **SAC** (off-policy with entropy regularization), and **TD3** (off-policy deterministic) — against two classical hand-designed controllers, **Pure Pursuit** and a **reactive LiDAR controller**.

The evaluation spans five complementary axes:

1. **Sample efficiency** — how fast each algorithm learns
2. **Final on-track performance** — reward, speed, collision rate
3. **Multi-seed stability** — variance across random seeds (report §6.4)
4. **Generalization** — performance on an unseen Berlin track (report §6.5)
5. **Reward shaping ablation** — effect of a steering-magnitude penalty (report §6.6)

The headline finding: **off-policy methods substantially outperform on-policy PPO and the classical baselines.** SAC delivers smooth, fast, stable racing on both the training track and the unseen Berlin track. PPO learns less efficiently and degrades sharply when generalizing.

---

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  F1TENTH Gym    │ ──▶ │  Env Wrapper    │ ──▶ │  RL Agent       │
│  (simulator)    │     │  (state, action │     │  PPO / SAC /    │
│  Ackermann +    │     │   reward fns)   │     │  TD3 (SB3)      │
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

For the ablation study (report §6.6), we add a steering penalty:
```
r_abl(s, a) = 0.1 · vx − 0.1 · |δ| − 10.0 · 𝟙[collision]
```

---

## Results

| Algorithm | Mean Reward | Mean Speed | Peak Speed | Stability (across seeds) | Berlin Generalization |
|---|---|---|---|---|---|
| Reactive LiDAR | 0.153 | 1.534 m/s | 1.98 m/s | n/a | — |
| Pure Pursuit | 0.196 | 1.958 m/s | 2.00 m/s | n/a | — |
| **PPO** | 0.138 | 1.376 m/s | 1.49 m/s | medium | severely degrades |
| **SAC** | **0.289** | **2.891 m/s** | 2.97 m/s | high | **robust** |
| **TD3** | 0.293 | 2.932 m/s | **3.0 m/s** | medium-high | moderate |

The TD3 row is from the report (§6.3), the stability column from §6.4 and the Berlin column from §6.5. See `report/Final_Project_Report.pdf` for the full analysis with learning curves, trajectory plots, and ablation breakdowns.

---

## Repository layout

```
f1tenth-rl/
├── src/                      # Training, evaluation, and baseline scripts
│   ├── train_ppo.py          # PPO training (Stable-Baselines3)
│   ├── train_sac.py          # SAC training
│   ├── train_td3.py          # TD3 training
│   ├── evaluate.py           # Generic eval script
│   ├── evaluate_and_plot_*.py  # Per-algo eval + plotting
│   ├── compare_all.py        # Cross-algorithm comparison
│   ├── pure_pursuit_baseline.py  # Pure Pursuit controller
│   ├── baseline_reactive.py  # Reactive LiDAR heuristic
│   ├── env_wrapper.py        # F1TENTH → Gym wrapper
│   └── f110_sb3_env.py       # Stable-Baselines3-compatible env
├── configs/                  # Experiment config files
├── maps/                     # Track maps (Levine, Berlin)
├── plots/                    # Saved training/eval figures
├── models/                   # Trained PPO and SAC checkpoints
├── notebooks/                # Analysis Jupyter notebooks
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
python train_sac.py    # 50,000 timesteps, ~30 min on CPU
python train_ppo.py    # 20,000 timesteps
python train_td3.py    # 50,000 timesteps
```

Trained models are saved to `models/`.

### Evaluation

```bash
cd src
python evaluate_and_plot_sac.py    # Evaluates SAC, saves plots
python compare_all.py              # Cross-algorithm comparison plots
```

### Running the classical baselines

```bash
cd src
python pure_pursuit_baseline.py
python baseline_reactive.py
```

---

## Hyperparameters

| Parameter | PPO | SAC | TD3 |
|---|---|---|---|
| Learning rate | 3e-4 | 3e-4 | 3e-4 |
| Discount γ | 0.99 | 0.99 | 0.99 |
| Batch size | 64 | 256 | 256 |
| Buffer size | — | 100K | 100K |
| Timesteps | 20K | 50K | 50K |
| Network | MLP | MLP | MLP |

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
- Fujimoto et al. (2018). *Twin Delayed Deep Deterministic Policy Gradient*.
- O'Kelly et al. *F1TENTH: An open-source benchmark for autonomous racing*.
- Coulter (1992). *Pure Pursuit Path Tracking Algorithm*.

---

## Author

**Mayank Goud Polagoni**
M.S. Robotics, Northeastern University
[mayankpolagoni.space](https://mayankpolagoni.space) · [linkedin.com/in/mayank-goud](https://linkedin.com/in/mayank-goud) · polagoni.m@northeastern.edu

Co-author: **Kushwanth Vellanki** (vellanki.ku@northeastern.edu)

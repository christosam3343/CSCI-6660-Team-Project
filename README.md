# Reinforcement Learning with Autonomous Track Racing

**Course:** CSCI 6660 – Artificial Intelligence  
**Instructor:** Dr. Vahid Behzadan  
**Team:** Shlok Gandhi and Christo Thomas  
**Institution:** University of New Haven

## Overview

This project compares Tabular Q-Learning and Approximate Q-Learning for autonomous driving on two-dimensional racing circuits. Both agents learn to select discrete driving actions that maximize cumulative reward while completing valid laps as quickly as possible.

We use Gymnasium's `CarRacing-v3` environment for vehicle physics and track generation. A shared environment wrapper extracts numerical features directly from the simulator, applies a common reward function, and records episode statistics.

A custom Pygame renderer displays the entire circuit, the car, and live racing telemetry.

Both reinforcement learning algorithms are trained on track seed 42 and evaluated on track seeds 42, 43, and 44.

A random policy and a hand-coded waypoint controller provide non-learning baselines.

## Project Objectives

- Implement and compare two reinforcement learning algorithms.
- Evaluate autonomous driving performance.
- Maximize valid lap completion and cumulative reward.
- Minimize lap time, crashes, and off-track events.
- Evaluate generalization to unseen racing circuits.
- Compare learned policies against non-learning baselines.

## Technologies

- Python 3.13
- Gymnasium (CarRacing-v3)
- Box2D
- Pygame
- NumPy
- Pandas
- Matplotlib
- Pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/christosam3343/CSCI-6660-Team-Project.git
cd CSCI-6660-Team-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

## Racing Environment

The environment uses numerical observations rather than raw RGB images.

### State Features

| Feature | Description |
|---|---|
| Speed | Normalized vehicle speed |
| Heading error | Difference between vehicle heading and track direction |
| Track offset | Signed lateral displacement from the track center |
| Curvature | Upcoming track curvature |
| Boundary proximity | Normalized proximity to the road boundary |

### Action Space

| Action ID | Action |
|---:|---|
| 0 | No action |
| 1 | Steer right |
| 2 | Steer left |
| 3 | Accelerate |
| 4 | Brake |

### Episode Conditions

- Physics frequency: 50 Hz
- Maximum episode duration: 60 simulated seconds
- Maximum episode steps: 3,000

A valid lap requires:

- 100% track coverage
- Zero off-track events
- Forward contact between the car's leading body point and the finish line

Episodes may also terminate due to a crash, excessive off-track displacement, or timeout.

## Agents

| Agent | Approach |
|---|---|
| Random baseline | Random discrete action selection |
| Waypoint baseline | Hand-coded waypoint-following controller |
| Tabular Q-Learning | Discretized states and a learned Q-table |
| Approximate Q-Learning | Feature-based approximation of action values |

The waypoint controller uses upcoming track waypoints, steering corrections, and speed control to navigate the circuit without reinforcement learning.

## Experimental Protocol

### Training

Both reinforcement learning agents are trained on track seed 42 using an identical environment interaction budget.

The agents share:

- Five numerical state features
- Five discrete driving actions
- The same reward function
- The same vehicle physics
- The same episode termination conditions
- The same training interaction budget
- A maximum episode duration of 60 simulated seconds

Algorithm-specific learning parameters may differ.

#### Training Configuration

| Parameter | Value |
|---|---|
| Training track seed | 42 |
| Training random seed | 123 |
| Training interaction budget per agent | 1,000,000 steps |
| Initial epsilon | 1.0 |
| Final epsilon | 0.05 |
| Epsilon decay | Linear over the first 80% of training |
| Discount factor | 0.99 |
| Default learning rate | 0.1 |
| Maximum episode steps | 3,000 |
| Training mode | Headless |
| Evaluation epsilon | 0.0 |

The training interaction budget is identical for both
reinforcement learning agents. Algorithm-specific
learning parameters and state representations may differ.

Track seeds 43 and 44 are reserved for evaluating
generalization and are not used for reinforcement
learning training or hyperparameter tuning.


### Evaluation

All four agents are evaluated on track seeds 42, 43, and 44, with 10 episodes per track.

| Track seed | Purpose |
|---:|---|
| 42 | Training-track evaluation |
| 43 | Unseen-track evaluation |
| 44 | Unseen-track evaluation |

Seeds 43 and 44 are excluded from reinforcement learning training and hyperparameter tuning.

Learning is disabled during evaluation, and trained agents use epsilon = 0.

Each agent is evaluated over 30 episodes, resulting in 120 evaluation episodes across all four agents.

### Evaluation Metrics

- Completed laps
- Valid lap rate
- Mean valid lap time
- Best valid lap time
- Mean cumulative reward
- Mean track completion
- Off-track rate
- Mean off-track events
- Crash rate
- Timeout rate
- Simulation time
- Execution time

## Baseline Results

The following results were collected using the finalized racing environment and finish-line detection logic.

| Metric | Random | Waypoint |
|---|---:|---:|
| Episodes | 30 | 30 |
| Completed laps | 0 | 30 |
| Valid laps | 0 | 30 |
| Valid lap rate | 0% | 100% |
| Mean valid lap time | N/A | 33.39s |
| Best valid lap time | N/A | 30.48s |
| Mean reward | -38.00 | 87.66 |
| Mean track completion | 8.32% | 100% |
| Off-track rate | 76.67% | 0% |
| Crash rate | 70% | 0% |
| Timeout rate | 30% | 0% |
| Mean off-track events | 0.77 | 0 |
| Mean execution time | 1.72s | 1.75s |
| Total execution time | 51.71s | 52.41s |

### Waypoint Performance by Track

| Track seed | Valid laps | Mean lap time | Mean reward |
|---|---:|---:|---:|
| 42 | 10/10 | 30.48s | 89.05 |
| 43 | 10/10 | 32.22s | 88.23 |
| 44 | 10/10 | 37.46s | 85.70 |

### Random Baseline Performance by Track

| Track seed | Valid laps | Mean coverage | Mean reward |
|---|---:|---:|---:|
| 42 | 0/10 | 11.84% | -32.69 |
| 43 | 0/10 | 7.03% | -40.10 |
| 44 | 0/10 | 6.10% | -41.20 |

The waypoint controller is deterministic. Repeated evaluations on the same track produce identical driving outcomes. Therefore, the 30 waypoint evaluation episodes represent three distinct track layouts rather than 30 independent layouts.

Final baseline results are stored in:

- `results/multi_track/random_final/`
- `results/multi_track/waypoint_final/`

## Performance Optimization

The environment skips unused RGB pixel observations during headless training and evaluation.

The optimization reduces computational overhead while preserving the numerical observations, vehicle physics, rewards, and episode outcomes.

A performance consistency test measured the following results:

| Metric | Original | Optimized |
|---|---:|---:|
| Benchmark execution time | 11.21s | 0.59s |
| Environment steps per second | 89.22 | 1703.02 |

The measured benchmark improvement was approximately 19.09x.

A separate 30-episode random baseline evaluation measured:

| Metric | Original | Optimized |
|---|---:|---:|
| Total execution time | 938.18s | 50.62s |
| Mean execution time | 31.27s | 1.69s |

All non-execution-time results were verified to be identical before and after optimization in that experiment.

These measurements are hardware-dependent.

## Visualization

The custom Pygame renderer provides:

- Full-track overhead view
- Manual and autonomous driving modes
- Multiple track layouts
- Automatic camera scaling
- Dedicated telemetry sidebar
- Color-coded driving actions
- Live reward and track coverage
- Numerical state feature visualization
- Finish-line contact visualization
- Episode status indicators

### Manual Driving

```bash
python demo.py
```

| Key | Action |
|---|---|
| Up arrow | Accelerate |
| Down arrow | Brake |
| Left arrow | Steer left |
| Right arrow | Steer right |
| R | Reset |
| ESC | Exit |

### Autonomous Waypoint Driving

```bash
python demo.py --agent waypoint --seed 42
```

Additional tracks:

```bash
python demo.py --agent waypoint --seed 43
python demo.py --agent waypoint --seed 44
```

## Running Baseline Evaluations

### Random Baseline

```bash
python evaluate_suite.py --agent random --seeds 42 43 44 --episodes-per-track 10 --name random_final
```

### Waypoint Baseline

```bash
python evaluate_suite.py --agent waypoint --seeds 42 43 44 --episodes-per-track 10 --name waypoint_final
```

Evaluation results are exported as CSV files containing episode-level statistics and aggregate summaries.

## Automated Testing

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

The shared environment currently passes 49 automated tests.

Tests cover:

- Environment initialization and reset
- Track consistency
- Numerical state features
- Reward calculations
- Episode termination
- Off-track limits
- Training framework
- Evaluation framework
- Performance optimization
- Multi-track evaluation
- Waypoint controller
- Finish-line contact detection

## Project Structure

```text
CSCI-6660-Team-Project/
├── agents/
│   ├── base_agent.py
│   ├── q_learning.py
│   ├── approximate_q_learning.py
│   └── waypoint_baseline.py
├── environment/
│   ├── racing_env.py
│   ├── renderer.py
│   ├── rewards.py
│   ├── state_features.py
│   └── track.py
├── docs/
├── models/
├── results/
├── slides/
├── tests/
├── config.py
├── demo.py
├── evaluate.py
├── evaluate_suite.py
├── train.py
├── smoke_test.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

# Reinforcement Learning with Autonomous Track Racing

**CSCI 6660 · Artificial Intelligence · University of New Haven**<br>
**Team Members: Christo Thomas and Shlok Gandhi**<br>
**Instructor: Dr. Vahid Behzadan**

- [Video Demonstration](https://youtu.be/95wYOQ01Ehs)
- [Presentation Slides](slides/Autonomous-Racing.pdf)
- [Project Proposal](slides/proposal.pdf)

## Problem and Objectives

Can a car learn to finish a lap within 60 seconds without leaving the road? We trained two Q-learning agents on one circuit and evaluated them on that circuit and two unfamiliar layouts. We compared their completion rates, lap times and rewards with a hand-coded waypoint controller.

Both final agents completed all 30 runs. The waypoint controller was fastest, averaging 33.39 seconds per lap. **The video shows an earlier tabular model (V2).** We kept its checkpoint so you can reproduce the presentation and compare it with the improved model (V3).

Christo implemented tabular Q-learning and Shlok implemented approximate Q-learning. We shared integration, evaluation, repository maintenance and documentation.

## Install and Run

Use **Python 3.13 and Git**. Run the commands from the project root after cloning. The repository includes the trained models, so you can run the demos immediately after installation.

### Windows

```sh
git clone https://github.com/christosam3343/CSCI-6660-Team-Project.git
cd CSCI-6660-Team-Project
py -3.13 -m venv .venv
```

### macOS

Install **Python 3.13** from the [official Python website](https://www.python.org/downloads/macos/) before proceeding.

```sh
git clone https://github.com/christosam3343/CSCI-6660-Team-Project.git
cd CSCI-6660-Team-Project
python3 -m venv .venv
```

### Activate the virtual environment:

- **Windows PowerShell:**  
`.\.venv\Scripts\Activate.ps1`
- **macOS or Linux:**  
`source .venv/bin/activate`

If your system uses `python3.13`, use that command when creating the environment.

```sh
python -m pip install -r requirements.txt
```

```sh
python -m pip check
```

### Watch a Lap

Run one command at a time in a desktop session. Press **Esc** to close the window. The two learned agents load saved checkpoints with exploration off.

| Controller | Command |
|---|---|
| Waypoint on track 42 | `python demo.py --agent waypoint --seed 42` |
| Final tabular model | `python demo_tabular.py --v3` |
| Approximate model | `python approx_alignment.py --demo` |
| Tabular model from the video | `python demo_tabular.py --alignment` |

To watch recorded training actions, run `python demo_tabular.py --v3 --replay` or `python approx_alignment.py --replay`. Replays illustrate training behavior. During evaluation, both agents use frozen models, meaning their learned Q-values or feature weights remain unchanged. They continue to observe the driving environment and select actions without further learning or exploration.

### Reproduce the Comparisons

```sh
python evaluate_suite.py --agent final
python evaluate_suite.py --agent comparison
```

Each command evaluates the waypoint controller and both learning algorithms. The first uses V3 and saves results under `results/reproduction/final/`. The second uses V2 and saves results under `results/reproduction/`. Each controller gets its own `episodes.csv` and `summary.csv`. Look for the `ALL` row in each summary. Rerunning a comparison replaces its local output. The published results remain in [results/multi_track](results/multi_track/).

For a quick check, run:

```sh
python evaluate_suite.py --agent final --episodes-per-track 1 --output-dir results/reproduction/quick
```

## How the Car Learns

Our [environment wrapper](environment/racing_env.py) uses Gymnasium’s CarRacing-v3 simulator and Box2D physics. It reports speed, heading error, lateral offset, road curvature and boundary proximity. The learned controllers combine heading, offset, curvature and the change in offset into an alignment error. Each decision selects one of five actions — coast, steer right, steer left, accelerate or brake. Both learners hold each action for up to three simulation steps.

- **[Waypoint controller](agents/waypoint_baseline.py)** looks ahead along the track, corrects steering toward a waypoint and reduces target speed on bends. It uses track geometry directly and requires no training.
- **[Tabular Q-learning](alignment_pilot.py)** uses the [Q-table update](agents/q_learning.py) to revise the value of the chosen action using discounted rewards and the best estimated next action value. V2 used 675 states. V3 groups speed and alignment into five bands each, giving 25 states and 125 action values. Similar situations now share a table row.
- **[Approximate Q-learning](approx_alignment.py)** uses six active features per decision, including speed with alignment and speed with curvature. The [linear agent](agents/approximate_q_learning.py) estimates each action value with a weighted sum. It updates the chosen action’s weights using the prediction error, which also affects other states that share those features.

The [shared reward](environment/rewards.py) rewards newly visited track tiles and a valid finish. It charges for elapsed time, penalizes leaving the road and applies a crash penalty. During training we added feedback for alignment, corner speed and inactivity. Evaluation uses only the shared reward.

## Training and Checkpoint Selection

Both final training runs used track 42, training seed 123 and a learning rate of 0.15. Both agents used an epsilon-greedy exploration strategy during training, gradually reducing exploration as learning progressed. During evaluation, exploration was disabled (ε = 0), and each agent selected the action with the highest estimated Q-value.  We selected checkpoints on track 42 by valid lap first, then coverage, then reward.

| Model | Training steps | Discount factor | Selected step |
|---|---:|---:|---:|
| Tabular V3 | 75,000 | 0.95 | 70,002 |
| Approximate | 100,000 | 0.99 | 85,000 |

To train from scratch, use new output folders each time. The training scripts protect existing results. These commands leave the bundled demo checkpoints in place.

```sh
python alignment_pilot.py --train --v3 --output-dir results/reproduction/train_v3
python approx_alignment.py --train --output-dir results/reproduction/train_approx
```

## Testing and Verification

The project includes automated tests and verification commands to
confirm that the trained agents reproduce their saved results.

### Verify Tabular Q-Learning

```sh
python demo_tabular.py --v3 --check
```

### Verify Approximate Q-Learning

```sh
python approx_alignment.py --verify
```

### Expected Results

The following results correspond to the best saved models evaluated
on track seed 42 with exploration disabled.

| Metric | Tabular Q-Learning | Approximate Q-Learning |
|---|---:|---:|
| Simulation steps | 1,775 | 1,574 |
| Track coverage | 100% | 100% |
| Lap time | 35.50 s | 31.48 s |
| Total reward | +86.54 | +88.55 |
| Off-track events | 0 | 0 |
| Valid lap | Yes | Yes |

Both verification commands run without opening the visualization window.

### Run Automated Tests

```sh
python -m pytest tests/ -q
```

The project includes 203 automated tests covering the racing
environment, state features, reward calculations, learning algorithms,
training procedures and evaluation framework.

All 203 tests passed during final integration testing on both
team members' computers.

## Results

Each controller ran ten times on each of three fixed layouts. Track 42 was used for training and checkpoint selection. Tracks 43 and 44 were held out of training. A valid lap required full coverage, a forward finish-line crossing and zero off-track events within 3,000 simulation steps (60 seconds at 50 Hz). Lap times below are simulation seconds, independent of computer speed.

| Final controller | Track 42 | Track 43 | Track 44 | Mean lap time | Valid laps | Mean reward |
|---|---:|---:|---:|---:|---:|---:|
| [Waypoint](results/multi_track/waypoint_final/summary.csv) | 30.48 | 32.22 | 37.46 | 33.39 | 30/30 | +87.66 |
| [Tabular V3](results/multi_track/tabular_v3/summary.csv) | 35.50 | 37.70 | 43.18 | 38.79 | 30/30 | +84.96 |
| [Approximate](results/multi_track/approx_alignment_final/summary.csv) | 31.48 | 35.00 | 40.12 | 35.53 | 30/30 | +86.59 |

All three controllers achieved 100% mean coverage with zero crashes, timeouts or off-track events. Approximate Q-learning averaged 3.26 seconds faster than tabular V3 and 2.14 seconds slower than the waypoint baseline.

### What Changed After the Presentation

The [original tabular model](docs/tabular_results.md) struggled to navigate the first sharp bend, achieving only 13.78% coverage on track 42 despite one million training steps.

The [V2 model demonstrated in the presentation](results/multi_track/tabular_alignment_final/summary.csv) improved considerably, reaching 96.11% coverage on track 42 before timing out. However, coverage dropped to 57.76% and 14.61% on unseen tracks 43 and 44, respectively. Across all three tracks, it averaged 56.16% coverage with zero valid laps in 30 evaluations.

Following the presentation, we continued improving Tabular Q-learning by reducing the state space from 675 to 25 states, strengthening alignment and speed-related reward shaping, and reducing the discount factor from 0.99 to 0.95. Reducing the number of discrete states allowed the agent to reuse learned action values across similar driving situations, potentially reducing the amount of experience required to learn effective driving behavior.

The improved [V3 model](results/multi_track/tabular_v3/summary.csv) achieved 100% track coverage across all three tracks, completing 30 out of 30 valid laps with zero crashes, zero timeouts and zero off-track events. It achieved a mean lap time of 38.79 seconds and a mean reward of +84.96.

| Metric | V2 (Presentation) | V3 (Final) |
|---|---:|---:|
| Training steps | 100,000 | 75,000 |
| Track 42 coverage | 96.11% | 100% |
| Track 43 coverage | 57.76% | 100% |
| Track 44 coverage | 14.61% | 100% |
| Mean coverage | 56.16% | 100% |
| Valid laps | 0/30 | 30/30 |
| Mean reward | +25.92 | +84.96 |
| Crashes | 10 | 0 |
| Timeouts | 20 | 0 |

The [best checkpoint](results/q_learning_alignment_v3/checkpoint_evaluation.csv)
was obtained at step 70,002, achieving 100% coverage. However, the
final checkpoint at step 75,000 achieved only 65.02% coverage before
crashing. This highlights the importance of evaluating intermediate
checkpoints throughout training.


### Limitations

Although both reinforcement learning agents achieved 100% track
coverage across all three evaluated tracks, several limitations remain.

**Limited track diversity:** Both agents were trained on a single
track and evaluated on only two unseen layouts. Additional testing
is required to assess performance across more complex circuits.

**Training stability:** The tabular agent's performance fluctuated
during training, making checkpoint selection important for
preserving the best-performing model.

**Training budget:** The final agents were trained using different
numbers of interactions, which limits direct comparisons of
learning efficiency.

**Evaluation diversity:** With exploration disabled, repeated runs
produced identical results on each track. This demonstrates
repeatability, although performance across different training
seeds remains unexplored.

**Lap time:** Both agents successfully completed every evaluated
lap, but the hand-coded waypoint controller remained faster.

## Future Improvements

- Train and evaluate both agents on a wider variety of track layouts.
- Experiment with additional state representations and reward functions.
- Improve cornering efficiency and reduce overall lap times.
- Evaluate training stability using multiple random seeds.
- Compare both algorithms under identical training budgets.

## Credits

[Gymnasium](https://github.com/Farama-Foundation/Gymnasium) provides CarRacing-v3 and track generation. [Box2D](https://github.com/pybox2d/pybox2d) provides vehicle physics. We use [NumPy](https://numpy.org/) for numerical computation, [Pygame](https://www.pygame.org/) for visualization and [pytest](https://pytest.org/) for testing. The [dependency list](requirements.txt) also includes [pandas](https://pandas.pydata.org/) and [Matplotlib](https://matplotlib.org/). The simulator generates the driving observations and tracks. No external training dataset is required.

We used OpenAI’s ChatGPT for coding assistance, debugging, training experiments and documentation. We ran the saved models and checked their results on both team members’ computers

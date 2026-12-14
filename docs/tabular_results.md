# Initial tabular model (historical results)

This report covers the original million-step run. See the [final comparison](../README.md#results) for the revised agents used in the demonstration.

Christo Thomas · CSCI 6660 · University of New Haven

## What the agent learned

The tabular agent covered 13.78% of the training track without going off track, but ran out of time in every trial. On the two unseen tracks, it crashed in every trial. It did not learn to complete a lap.

## Evaluation design

The reference model trained for 1,000,000 interactions on track 42 with training seed 123, learning rate 0.1 and discount factor 0.99. We evaluated the saved Q-table with exploration disabled and no weight updates. Each controller ran 10 times on each of three fixed tracks with the original rewards and a 60-second limit.

| Controller | Track 42 | Track 43 | Track 44 | Mean coverage | Valid laps | Crashes | Timeouts | Mean reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 11.84% | 7.03% | 6.10% | 8.32% | 0/30 | 21 | 9 | −38.00 |
| Tabular Q-learning | 13.78% | 6.93% | 6.30% | 9.01% | 0/30 | 20 | 10 | −12.36 |
| Waypoint | 100% | 100% | 100% | 100% | 30/30 | 0 | 0 | +87.66 |

Track columns show mean coverage. The waypoint controller averaged 33.39 seconds per valid lap. Neither of the other controllers recorded a valid lap time.

## Interpreting the comparison

The tabular agent averaged 0.68 percentage points more coverage than random across all three tracks, calculated before rounding. On held-out tracks 43 and 44 alone, coverage averaged 6.62% for tabular and 6.57% for random. Most of the difference came from the familiar track. The higher reward did not translate into reliable cornering.

The frozen tabular policy produced identical coverage across the 10 repetitions on each track. The results describe one trained model on three layouts, including just two unseen layouts. Repeating a layout does not measure variation across independently trained models.

## Demonstration and interpretation

The compact training replay shows episode 38 with 5% exploration. It reached 35.69% coverage without an off-track event and timed out. This illustrates a trajectory observed during training with a different state representation. Keep it separate from the reference model's frozen evaluation.

## Reproduce the evaluation

Run from the repository root. The command below uses a separate output name to preserve the original CSVs.

```powershell
python evaluate_suite.py --agent agents.q_learning:QLearningAgent --model models/q_learning_reference_1m.npz --name q_learning_reproduction --seeds 42 43 44 --episodes-per-track 10
```

The training settings are in `results/q_learning_reference_1m_config.json`. Each of the `q_learning_final`, `random_final` and `waypoint_final` directories under `results/multi_track/` contains `episodes.csv` and `summary.csv`.

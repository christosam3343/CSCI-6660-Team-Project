# Reinforcement Learning with Autonomous Track Racing

**Course:** CSCI 6660 – Artificial Intelligence  
**Instructor:** Dr. Vahid Behzadan  
**Team:** Shlok Gandhi and Christo Thomas  
**Institution:** University of New Haven

## Overview

This project compares Q-Learning and Approximate Q-Learning for autonomous driving on a two-dimensional racing circuit. Both agents will learn to select discrete driving actions that maximize cumulative reward while completing valid laps as quickly as possible.

We use Gymnasium's `CarRacing-v3` environment for vehicle physics and track generation. A shared wrapper extracts numerical features from the simulator, applies a common reward function, and records episode statistics. A custom Pygame renderer displays the entire circuit, the car, and live reinforcement learning telemetry.

The experiment uses the same fixed circuit (track seed 42), actions, rewards, episode limits, training step budget and evaluation protocol for both learning algorithms. A random policy provides a non-learning baseline.
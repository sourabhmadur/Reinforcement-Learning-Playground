# Tabular Methods: Policy Iteration and Value Iteration

This folder has implementations of policy iteration and value iteration for a simple 4x4 grid world, starting from the top left and with the terminal state being the bottom-right state.

| Algorithm | Code |
|---|---|
| Policy iteration | [policy_iteration_gridworld.py](policy_iteration_gridworld.py) |
| Value iteration | [value_iteration_gridworld.py](value_iteration_gridworld.py) |

## Environment

- **Transitions:** The transition dynamics in this environment are deterministic, as taking an action from a state would always deterministically end up at another state with probability 1 in the grid. This makes the Bellman equation simpler for estimating V.
- **Rewards:** We receive a reward of -1 for each state except the terminal state, where we receive a reward of 0, and any transition from this state would end up in that state.

## Algorithms

From Sutton-Barto

### Policy iteration

![Policy iteration algorithm](policy_iteration.png)

### Value iteration

![Value iteration algorithm](value_iteration.png)

## Results

Both policy iteration and value iteration converge to the following optimal state values and optimal policy. `G` is the terminal state, and cells with two arrows have two equally good actions.

### Optimal state values

```text
┌──────┬──────┬──────┬──────┐
│  -6  │  -5  │  -4  │  -3  │
├──────┼──────┼──────┼──────┤
│  -5  │  -4  │  -3  │  -2  │
├──────┼──────┼──────┼──────┤
│  -4  │  -3  │  -2  │  -1  │
├──────┼──────┼──────┼──────┤
│  -3  │  -2  │  -1  │   0  │
└──────┴──────┴──────┴──────┘
```

### Optimal policy

```text
┌──────┬──────┬──────┬──────┐
│ ↓ →  │ ↓ →  │ ↓ →  │  ↓   │
├──────┼──────┼──────┼──────┤
│ ↓ →  │ ↓ →  │ ↓ →  │  ↓   │
├──────┼──────┼──────┼──────┤
│ ↓ →  │ ↓ →  │ ↓ →  │  ↓   │
├──────┼──────┼──────┼──────┤
│  →   │  →   │  →   │  G   │
└──────┴──────┴──────┴──────┘
```

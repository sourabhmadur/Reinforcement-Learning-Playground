# Monte Carlo Control with Exploring Starts on Taxi

First-visit, on-policy Monte Carlo ES from Sutton-Barto, on gymnasium's `Taxi-v4`.

| File | What it does |
|---|---|
| [on_policy_mc_control_taxi_es_first_visit.py](on_policy_mc_control_taxi_es_first_visit.py) | Trains the policy and saves the best one |
| [on_policy_mc_control_taxi_es_inference.py](on_policy_mc_control_taxi_es_inference.py) | Runs the saved policy and records the GIF |

The goal is to see the limitations of the textbook algorithm, so the learning update is the one from the book: `Q(s,a)` is the plain average of all returns.

## Design choices

- **Exploring starts:** every episode starts from a random state (any of the 500, including those with the passenger already in the taxi) and a random first action.
- **30-step limit during training:** a deterministic policy can loop forever, so episodes need a cutoff. The longest optimal ride from a normal start takes 18 steps. Evaluation uses the normal 200 steps.

## Results

The best possible mean reward on the 100 evaluation episodes is **7.69** (from value iteration). After 500,000 training episodes, the algorithm is still below it:

| Training seed | Best mean reward | Starts with an optimal route (out of 300) |
|---|---|---|
| 0 | 6.21 | 161 |
| 1 | 5.57 | 131 |
| 2 | 6.59 | 157 |

Every ride ends in a delivery, but about half of them take a longer route than needed. With seed 0, the reward reaches 6.21 after 220,000 episodes and is the same at the end of training.

### Evaluation reward over training

![Mean evaluation reward over 500,000 training episodes, levelling off below the optimal 7.69](on_policy_mc_control_taxi_es_first_visit.png)

This is seed 0. The policy is evaluated on the same 100 episodes every 5,000 training episodes.

### What is learned in the initial spike?

The reward jumps from about -1330 to -196 in the first 5,000 episodes. In that time, the policy only learns to stop making illegal pickups and drop-offs. It doesn't learn to deliver passengers yet.

![Policy before training, after 5,000 episodes and at the end of training, for a passenger waiting at B who wants to go to Y](on_policy_mc_control_taxi_es_policy_after_spike.png)

This is the seed 0 policy for a passenger waiting at B who wants to go to Y.

| Training episodes | Mean reward | Illegal actions per episode | Passengers delivered (out of 100) |
|---|---|---|---|
| 0 | -1330 | 126 | 0 |
| 5,000 | -196 | 0 | 2 |
| 100,000 | -66 | 0 | 65 |
| 495,000 | 6.2 | 0 | 100 |

- **Why about -200:** after 5,000 episodes, 98 of the 100 episodes run to the 200-step limit at -1 per step. In 70 of them the taxi drives into a wall forever, and in 28 it goes back and forth between two cells.
- **Why illegal actions go first:** the -10 penalty comes right away, while the +20 needs a full correct sequence of driving, pickup and drop-off.
- **It avoids too much:** even at B, where picking up is correct, the policy after 5,000 episodes drives into a wall instead.

### Does training for longer help?

Yes, but slowly. This is the mean reward when the same algorithm keeps training:

| Training seed | 500k episodes | 1M | 2M | 3M | 4M |
|---|---|---|---|---|---|
| 0 | 6.23 | 6.81 | 7.35 | 7.55 | 7.63 |
| 1 | 5.79 | 6.13 | 7.23 | 7.45 | 7.51 |
| 2 | 6.59 | 7.01 | 7.27 | 7.43 | 7.45 |

![Mean evaluation reward over 4 million training episodes for three seeds, slowly approaching the optimal 7.69](on_policy_mc_control_taxi_es_longer_training.png)

It gets close to 7.69, but none of the runs reach it in 4 million episodes, and each extra million helps less than the one before. These runs used a faster copy of the environment that gives the same rewards as the training script.

## Limitations

**Old returns never leave the average.** Early policies loop until the cutoff, so nearly every action gets bad returns at first. Those returns describe policies that are no longer followed, but they count as much as new ones.

**Actions the policy doesn't pick are rarely updated.** They mostly rely on exploring starts, and each state-action pair is the start only once in 3,000 episodes. So the best action recovers slowly, while the current one keeps collecting good returns.

One state from the seed 0 run shows both, after 500,000 episodes:

| Action | True value | Learned `Q` | Returns averaged |
|---|---|---|---|
| South (chosen by the policy) | 6 | -2.6 | 6,813 |
| East (actually the best) | 8 | -6.0 | 155 |

Both values are far too low, and the better action looks worse, so the policy stays with the longer route.

### Learned policy in action

![Learned policy picking up and dropping off the passenger in 10 evaluation episodes](on_policy_mc_control_taxi_es.gif)

The taxi is yellow when it is empty and turns green while the passenger is on board.

**Run details:** training seed 0, 500,000 training episodes with a 30-step limit. The saved policy is the one from episode 220,000, the first to reach the run's best mean reward of 6.21.

The GIF shows the first 10 of the 100 evaluation episodes, with the normal 200-step limit. All 10 passengers are delivered, with a mean reward of 6.3. An optimal policy gets 8.7 on the same episodes.

To record it again, run `python on_policy_mc_control_taxi_es_inference.py` (needs `gymnasium[toy-text]`, `numpy` and `pillow`).

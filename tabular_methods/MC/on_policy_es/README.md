# On policy Monte Carlo Control with Exploring Starts on Taxi

First-visit, on-policy Monte Carlo ES from Sutton-Barto, on gymnasium's `Taxi-v4`.

| File | What it does |
|---|---|
| [on_policy_mc_control_taxi_es_first_visit.py](on_policy_mc_control_taxi_es_first_visit.py) | Trains the policy and saves the best one |
| [on_policy_mc_control_taxi_es_inference.py](on_policy_mc_control_taxi_es_inference.py) | Runs the saved policy and records the GIF |
| [learning_animation.py](../learning_animation.py) | Makes the learning animation for both on-policy methods |

## Algorithm

From Sutton-Barto

![Monte Carlo ES algorithm](algorithm.png)

## Environment

The taxi drives on a 5x5 grid, picks up a passenger at one of four stops (R, G, Y, B) and drops them off at another.

- **State:** one number from 0 to 499 that combines the taxi's row and column, where the passenger is (one of the four stops, or in the taxi) and the destination. The agent only sees the number, so it learns each state separately.
- **Actions:** south, north, east, west, pick up and drop off.
- **Rewards:** -1 per step, -10 for an illegal pickup or drop-off, and +20 for delivering the passenger.

# What the train script does? 

Trains on policy MC with exploring starts on the taxi problem, which has 500 states and 6 actions. So a total of 3000 (s,a) pairs to learn the Q value for.


- **Exploring starts:** every episode starts from a random state and a random first action, then follows the greedy policy.
- **Plain average:** `Q(s,a)` is the average of all returns, as in the textbook, with no discounting (`gamma = 1`).
- **30-step limit during training:** this cuts looping episodes off early. Evaluation uses the normal 200 steps.

To train it again, run `python on_policy_mc_control_taxi_es_first_visit.py` (needs `gymnasium[toy-text]`, `numpy` and `matplotlib`). It saves the best policy and the reward plot.

## Experiments and Results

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

### Watch it learn

https://github.com/user-attachments/assets/726b5d9f-9c78-4374-a198-764e62597c2a

- **One ride, replayed:** every episode shown is a real training episode that starts in the same state: the taxi in the middle, the passenger at B, going to Y. There are eight of them, from the start of training to episode 490,000.
- **Two grids:** the left one is the policy for driving to the passenger, and the right one is for when the passenger is in the taxi. The taxi leaves a streak behind it and moves to the right grid after the pickup.
- **Arrows:** the bright arrow is the greedy action. Arrow lengths are a softmax over the `Q` values of all six actions in that state (temperature 1), so four tiny arrows mean the agent hasn't learned a preference yet, and one long arrow means a clear one. This is only for the drawing: the agent doesn't use softmax to choose actions.
- **Labels on the taxi:** `-10` is an illegal pickup or drop-off, `+20` is the delivery, and `random` is the random first action of an exploring start.
- **Colors:** what happens if you follow the arrows from that state: it never arrives (dark), arrives with a detour (amber) or takes the best route (green).
- **Between episodes:** the policy fast-forwards through training, and the line at the bottom shows how far along it is.

The animation shows one ride. This is the share of all 400 states where the passenger isn't already at the destination:

| Training episodes | Best route | Arrives, with a detour | Never arrives |
|---|---|---|---|
| 5,000 | 11% | 2% | 88% |
| 50,000 | 36% | 8% | 56% |
| 100,000 | 46% | 27% | 27% |
| 500,000 | 61% | 39% | 0% |

Good actions spread outwards from the drop-off, one cell at a time. The policy for driving to the passenger can only improve once the ride after the pickup works. For this ride, that takes until about episode 200,000.

This is seed 0. To make it again, run `python ../learning_animation.py` (needs `gymnasium[toy-text]`, `numpy`, `pillow` and `ffmpeg`). It makes the animations for both on-policy methods.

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

## Lessons and observations 
- **spike in reward function after 5,000 episodes** 
We see that there is a spike in the reward function after about 5,000 episodes. That's where the model learns to not take illegal actions, like picking up or dropping off where it is not allowed. Then the reward is about -200, which is the limit on the number of steps per episode. The taxi wanders aimlessly without picking up or dropping off, and from then on, it learns the optimal policy asymptotically converging to the optimal. 

- **slow convergence** As the agent learns a suboptimal policy(like the wandering policy above that it learns after ~5k episodes), the only way out of that, for a given state and action is by exploring starts landing on that state-action pair. The chance for this is about 1 in 3,000. That's probably why it takes so many episodes to get close to the true action values for all the states. Having a soft policy would make sure that we explore more aggressively compared to exploring starts as we explore at each step of the episode. 


### Learned policy in action

![Learned policy picking up and dropping off the passenger in 10 evaluation episodes](on_policy_mc_control_taxi_es.gif)

The taxi is yellow when it is empty and turns green while the passenger is on board.

**Run details:** training seed 0, 500,000 training episodes with a 30-step limit. The saved policy is the one from episode 220,000, the first to reach the run's best mean reward of 6.21.

The GIF shows the first 10 of the 100 evaluation episodes, with the normal 200-step limit. All 10 passengers are delivered, with a mean reward of 6.3. An optimal policy gets 8.7 on the same episodes.

To record it again, run `python on_policy_mc_control_taxi_es_inference.py` (needs `gymnasium[toy-text]`, `numpy` and `pillow`).

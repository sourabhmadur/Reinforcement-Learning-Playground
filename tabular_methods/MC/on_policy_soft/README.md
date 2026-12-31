# On-policy Monte Carlo Control with an Epsilon-soft Policy on Taxi

First-visit, on-policy Monte Carlo control for epsilon-soft policies from Sutton-Barto, on gymnasium's `Taxi-v4`. It replaces the exploring starts of [Monte Carlo ES](../on_policy_es/README.md) with a policy that takes a random action with probability epsilon at every step.

| File | What it does |
|---|---|
| [on_policy_mc_control_taxi_first_visit_soft_policy.py](on_policy_mc_control_taxi_first_visit_soft_policy.py) | Trains the policy and saves the best one |
| [on_policy_mc_control_taxi_soft_policy_inference.py](on_policy_mc_control_taxi_soft_policy_inference.py) | Runs the saved policy and records the GIF |
| [epsilon_analysis.py](epsilon_analysis.py) | Runs the epsilon sweep and longer training, and draws their plots |
| [learning_animation.py](../learning_animation.py) | Makes the learning animation for both on-policy methods |

As with exploring starts, `Q(s,a)` is the plain average of all returns, so the limitations of the textbook algorithm stay visible.

## Algorithm

From Sutton-Barto

![On-policy first-visit Monte Carlo control algorithm for epsilon-soft policies](algorithm.png)

The Taxi environment is described on the [exploring starts page](../on_policy_es/README.md#environment).

## Design choices

- **Epsilon 0.1:** the training script uses a typical small value. The sweep below shows that it isn't the best one for this problem.
- **Random starting state:** every episode starts from any of the 500 states. Unlike exploring starts, the first action follows the policy.
- **30-step limit during training:** this cuts looping episodes off early. Evaluation uses the normal 200 steps.
- **Greedy evaluation:** the policy explores while training, but it is evaluated and saved without the random actions.

## Results

The best possible mean reward on the 100 evaluation episodes is **7.69** (from value iteration). With epsilon 0.1, after 500,000 training episodes:

| Training seed | Mean reward | Starts with an optimal route (out of 300) | Exploring starts, mean reward |
|---|---|---|---|
| 0 | 6.73 | 199 | 6.23 |
| 1 | 6.69 | 202 | 5.79 |
| 2 | 6.41 | 183 | 6.59 |

Every passenger is delivered, but about a third of the routes are longer than needed.

### Evaluation reward over training

![Mean evaluation reward over 500,000 training episodes with epsilon 0.1, levelling off below the optimal 7.69](on_policy_mc_control_taxi_first_visit_soft_policy.png)

This is seed 0. It reaches about 6 after 65,000 episodes, while exploring starts needs about 220,000.

### Epsilon sweep

![Mean evaluation reward during training for eight values of epsilon](epsilon_sweep.png)

Mean reward for seeds 0, 1 and 2:

| Epsilon | 100,000 episodes | 500,000 episodes |
|---|---|---|
| 0.01 | -181.26, -139.48, -102.12 | -57.82, 4.63, 4.67 |
| 0.03 | -123.85, -41.40, -16.68 | 5.17, 5.61, 5.51 |
| 0.1 | 5.99, -2.40, -0.69 | 6.73, 6.69, 6.41 |
| 0.2 | 7.15, 6.85, 6.89 | 7.49, 7.33, 7.45 |
| **0.3** | **7.61, 7.45, 7.59** | **7.63, 7.67, 7.67** |
| 0.5 | -2.64, 3.57, 5.62 | 7.69, 7.69, 7.69 |
| 0.7 | -81.03, -116.17, -72.49 | -87.13, -85.06, -76.70 |
| 1.0 | -200, -200, -200 | -200, -200, -200 |

- **Too small (0.01 to 0.1):** the policy gets stuck in loops early on and rarely tries anything else. This leaves many bad returns in `Q`, and better actions are tried too rarely to outweigh them.
- **Best (0.3):** it is close to optimal after 100,000 episodes and stays there.
- **0.5 is unstable:** it ends at the optimal 7.69 on all three seeds, but the reward keeps dropping during training, because a few states switch between good and bad actions.
- **Too large (0.7 and 1.0):** with this much randomness, episodes rarely finish within 30 steps. Even an optimal policy with epsilon 0.7 would finish only 16% of them. So most returns are cut off before the +20.

The problem with 0.7 is the step limit, not the exploration. With `MAX_TRAIN_STEPS = 200`, it reaches 7.63 to 7.67 after 150,000 episodes. Epsilon 1.0 still fails, because fully random driving finishes very few episodes even in 200 steps.

**The random actions don't lower the ceiling here.** `Q` measures a policy that sometimes acts randomly, so its greedy action could differ from the optimal one. In Taxi it doesn't matter: without a step limit, the best epsilon-soft policy scores 7.69 when acting greedily, for every epsilon in the sweep.

### Watch it learn

https://github.com/user-attachments/assets/12917501-72fd-49e4-ba2e-f53c20ccbe91

- **One ride, replayed:** every episode shown is a real training episode that starts in the same state: the taxi in the middle, the passenger at B, going to Y. There are eight of them, from the start of training to episode 490,000.
- **Two grids:** the left one is the policy for driving to the passenger, and the right one is for when the passenger is in the taxi. The taxi leaves a streak behind it and moves to the right grid after the pickup.
- **Arrows:** the bright arrow is the greedy action. Arrow lengths are a softmax over the `Q` values of all six actions in that state (temperature 1), so four tiny arrows mean the agent hasn't learned a preference yet, and one long arrow means a clear one. This is only for the drawing: the agent doesn't use softmax to choose actions.
- **Labels on the taxi:** `-10` is an illegal pickup or drop-off, `+20` is the delivery, and `random` is a random action from the epsilon-soft policy.
- **Colors:** what happens if you follow the arrows from that state: it never arrives (dark), arrives with a detour (amber) or takes the best route (green).
- **Between episodes:** the policy fast-forwards through training, and the line at the bottom shows how far along it is.

The animation shows one ride. This is the share of all 400 states where the passenger isn't already at the destination:

| Training episodes | Best route | Arrives, with a detour | Never arrives |
|---|---|---|---|
| 5,000 | 13% | 1% | 86% |
| 50,000 | 54% | 40% | 6% |
| 100,000 | 54% | 46% | 0% |
| 500,000 | 72% | 28% | 0% |

The random actions break the taxi out of loops, so dark states disappear much sooner than with [exploring starts](../on_policy_es/README.md), where 56% still never arrive after 50,000 episodes. This ride is first delivered around episode 50,000.

This is seed 0. To make it again, run `python ../learning_animation.py` (needs `gymnasium[toy-text]`, `numpy`, `pillow` and `ffmpeg`). It makes the animations for both on-policy methods.

### What is learned first?

![Greedy policy after 5,000, 50,000 and 495,000 episodes, for a passenger waiting at B who wants to go to Y](policy_during_training.png)

This is seed 0 with epsilon 0.1, for a passenger waiting at B who wants to go to Y.

| Training episodes | Mean reward | Illegal actions per episode | Passengers delivered (out of 100) |
|---|---|---|---|
| 5,000 | -179 | 0 | 10 |
| 50,000 | -14 | 0 | 90 |
| 495,000 | 6.7 | 0 | 100 |

As with exploring starts, it first learns to avoid illegal pickups and drop-offs, because the -10 comes right away. Deliveries come much sooner though: after 50,000 episodes it delivers 90 passengers, while exploring starts delivers 27.

### Does training for longer help?

![Mean evaluation reward over 4 million training episodes for three seeds with epsilon 0.1](longer_training.png)

| Training seed | 500k episodes | 1M | 2M | 3M | 4M |
|---|---|---|---|---|---|
| 0 | 6.73 | 6.83 | 7.11 | 7.25 | 7.33 |
| 1 | 6.69 | 6.97 | 7.31 | 7.47 | 7.47 |
| 2 | 6.41 | 6.73 | 6.95 | 7.17 | 7.35 |

Yes, but slowly. Changing epsilon helps far more: 0.3 does better after 100,000 episodes than 0.1 does after 4 million on two of the three seeds, and about the same on the third.

## Observations

**Epsilon has to be tuned, and it depends on the step limit.** Too little exploration keeps the policy in loops, and too much means episodes don't finish. Unlike ES, this has to be tuned. 

**Faster convergence:** it seems to converge slightly faster than exploring starts. This makes sense as we are exploring more aggressively at each step as opposed to only at the beginning.

### Learned policy in action

![Learned policy picking up and dropping off the passenger in 10 evaluation episodes](on_policy_mc_control_taxi_soft_policy.gif)

The taxi is yellow when it is empty and turns green while the passenger is on board.

**Run details:** training seed 0, epsilon 0.1, 500,000 training episodes with a 30-step limit. The saved policy is the one from episode 440,000, the first to reach the run's best mean reward of 6.73.

The GIF shows the first 10 of the 100 evaluation episodes, with the normal 200-step limit. All 10 passengers are delivered, with a mean reward of 7.5. An optimal policy gets 8.7 on the same episodes.

To make the results again (needs `gymnasium[toy-text]`, `numpy`, `matplotlib` and `pillow`):

- **Training and reward plot:** run `python on_policy_mc_control_taxi_first_visit_soft_policy.py`. It also saves the best policy.
- **GIF:** run `python on_policy_mc_control_taxi_soft_policy_inference.py`.
- **Sweep, longer training and policy plots:** run `python epsilon_analysis.py`. It uses a faster copy of the environment that gives the same scores as the training script.

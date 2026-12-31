# SARSA on Taxi

SARSA, the on-policy temporal-difference (TD) control method from Sutton-Barto, on gymnasium's `Taxi-v4`. The environment is described on the [Monte Carlo exploring starts page](../../MC/on_policy_es/README.md#environment).

| File | What it does |
|---|---|
| [sarsa_taxi.py](sarsa_taxi.py) | Trains the policy, saves the best one and plots the reward |
| [sarsa_analysis.py](sarsa_analysis.py) | Runs the epsilon and alpha sweeps, and draws their plots |
| [sarsa_animation.py](sarsa_animation.py) | Makes the learning animation |

## Algorithm

After every step, the value of the action just taken moves towards the reward plus the value of the next action:

```text
Q(s, a) ← Q(s, a) + alpha * (r + gamma * Q(s', a') - Q(s, a))
```

Both `a` and `a'` are chosen by the same epsilon-greedy policy, which makes it on-policy. Monte Carlo waits for the end of the episode and uses the full return instead.

## Design choices

- **Settings:** `alpha = 0.1`, `epsilon = 0.1`, no discounting (`gamma = 1`), 20,000 episodes and `Q` starting at 0.
- **Normal starts and the normal 200-step limit:** Monte Carlo needed random starting states and a 30-step limit. SARSA learns during the episode, so it can get out of a loop without the episode being cut short.
- **The 200-step cutoff counts as an ending:** the last update then uses only the reward. Strictly, the next state still has a value there. In a test on five seeds, both versions learned the optimal policy at a similar speed.

## Results

The best possible mean reward on the 100 evaluation episodes is **7.69** (from value iteration). SARSA first reaches it after 3,500 to 5,500 episodes on five seeds. [Epsilon-soft Monte Carlo](../../MC/on_policy_soft/README.md) with the same epsilon is still below it after 4 million.

![Mean evaluation reward over 20,000 training episodes, reaching the optimal 7.69](sarsa_taxi.png)

This is seed 0. The policy is evaluated without random actions, every 500 training episodes.

### Watch it learn

https://github.com/user-attachments/assets/1c14babe-2010-4ec5-afc6-252617975e4c

- **One ride, replayed:** seven real training episodes that start in the same state: the taxi just above Y, the passenger at B, going to Y.
- **Arrows:** the bright arrow is the greedy action. Arrow lengths are a softmax over the `Q` values of all six actions in that state (temperature 1), so four tiny arrows mean the agent hasn't learned a preference yet, and one long arrow means a clear one. This is only for the drawing: the agent doesn't use softmax to choose actions.
- **Arrows change while the taxi drives:** SARSA learns after every step, so values update in the middle of an episode. A white outline marks a cell whose best action changes. In the Monte Carlo animations, they only change after the episode ends.
- **Colors:** what happens if you follow the arrows from that state: it never arrives (dark), arrives with a detour (amber) or takes the best route (green).
- **Long episodes:** the first 30 steps play at normal speed, and the rest is sped up.

| Episode | What happens |
|---|---|
| 194 | Picks up the passenger, but doesn't deliver within 200 steps |
| 431 | Delivered in 109 steps |
| 878 | Delivered in 56 steps |
| 1,101 | Delivered in 26 steps |
| 1,447 | Delivered in 18 steps |
| 2,181 | Delivered in 15 steps, the best possible route |
| 19,023 | Delivered in 16 steps, because of one random illegal action |

This is the share of all 400 states where the passenger isn't already at the destination:

| Training episodes (about) | Best route | Arrives, with a detour | Never arrives |
|---|---|---|---|
| 500 | 26% | 2% | 72% |
| 1,000 | 47% | 2% | 50% |
| 2,000 | 82% | 1% | 17% |
| 5,000 | 98% | 0% | 1% |
| 20,000 | 100% | 0% | 0% |

As with Monte Carlo, good actions spread outwards from the drop-off. The difference is speed: epsilon-soft Monte Carlo needed 500,000 episodes to get 72% of states onto the best route.

### Epsilon sweep

![Mean evaluation reward during training for eight values of epsilon](epsilon_sweep.png)

`alpha` is 0.1. Rewards are the mean of seeds 0 to 4. "Near optimal" means a reward of at least 7.6.

| Epsilon | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
|---|---|---|---|---|---|
| **0** | **-2.37** | **7.69** | **7.69** | **7.69** | **100% of evaluations** |
| 0.01 | -6.44 | 7.69 | 7.69 | 7.69 | 100% |
| 0.03 | -8.06 | 7.69 | 7.69 | 7.69 | 100% |
| 0.1 | -23.22 | 6.06 | 7.69 | 7.69 | 94% |
| 0.2 | -64.85 | -17.72 | -2.53 | 6.07 | 50% |
| 0.3 | -96.67 | -53.61 | -21.60 | -10.89 | 4% |
| 0.5 | -134.96 | -99.27 | -52.11 | -11.23 | 0% |
| 1.0 | -150.79 | -214.00 | -508.05 | -503.88 | 0% |

- **Less exploration converges faster.** This is the opposite of Monte Carlo, where 0.3 was best and small values got stuck in loops.
- **Even epsilon 0 works.** When the taxi loops, every step costs -1 and lowers the value of the looping actions, until another action looks better. So SARSA explores without random actions. It also worked on three seeds with `Q` starting at -50 instead of 0.
- **More exploration makes the values noisier.** SARSA learns from the next action it takes, including the random ones, and with a fixed `alpha` that noise never averages out. The best policy is still within reach: with epsilon 0.3 and an `alpha` that shrinks after 15,000 episodes, both seeds I tried ended at 7.69 after 60,000 episodes. With `alpha` fixed, they ended at -4.6 and -6.8.

### Alpha sweep

![Mean evaluation reward during training for eight values of alpha](alpha_sweep.png)

Epsilon is 0.1.

| Alpha | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
|---|---|---|---|---|---|
| 0.01 | -241.75 | -228.11 | -134.40 | -35.78 | 0% of evaluations |
| 0.03 | -189.59 | -131.21 | -2.91 | 7.69 | 86% |
| **0.1** | **-23.22** | **6.06** | **7.69** | **7.69** | **94%** |
| 0.2 | 4.75 | 5.95 | 6.02 | 0.68 | 60% |
| 0.3 | -19.03 | 2.13 | -6.44 | -16.45 | 6% |
| 0.5 | -41.04 | -34.08 | -41.01 | -50.19 | 0% |
| 0.7 | -245.55 | -133.56 | -157.46 | -111.21 | 0% |
| 1.0 | -568.28 | -720.45 | -726.60 | -693.15 | 0% |

- **Too small (0.01, 0.03):** stable but slow. 0.03 needs about 12,000 episodes to get near the optimum, and 0.01 doesn't get there in 20,000.
- **Best (0.1):** fast enough, and mostly stays at the optimum.
- **Too large (0.2 and up):** it learns quickly, then keeps jumping around. One unlucky random action can change a value enough to flip the best action and create a loop. Each evaluation episode that gets stuck scores about -200, so a few of them ruin the average.
- **Alpha and epsilon work together.** Without random actions, a large `alpha` does much less harm: with epsilon 0, `alpha = 0.5` ended at 7.63 to 7.69 on three seeds.

## Observations

- **SARSA fixes the slow convergence of Monte Carlo here.** It updates after every step, and newer updates count more, so bad values from early policies fade away. In the Monte Carlo average they never leave.
- **The price is noise.** A fixed `alpha` never settles completely, so even the best settings need care: with `alpha = 0.1` and `epsilon = 0.1`, 6% of the late evaluations dip below 7.6. Saving the best policy so far covers this.

## Run it again

These need `gymnasium[toy-text]`, `numpy` and `matplotlib`. The animation needs `pillow` and `ffmpeg` instead of `matplotlib`.

- **Training:** `python sarsa_taxi.py`
- **Sweeps:** `python sarsa_analysis.py`, about a minute
- **Animation:** `python sarsa_animation.py`, about half a minute

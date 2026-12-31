# SARSA on Taxi

SARSA is on-policy temporal-difference (TD) control. It updates `Q` after every step, using the value of the next action the policy actually takes. This runs it on gymnasium's `Taxi-v4`. The environment is described on the [Monte Carlo exploring starts page](../../MC/on_policy_es/README.md#environment).

## Algorithm

From Sutton-Barto

![SARSA algorithm](algorithm.png)

## Results

Settings: `alpha = 0.1`, `epsilon = 0.1`, `gamma = 1`, 20,000 episodes, and `Q` starts at 0. The policy is evaluated without random actions on the same 100 episodes every 500 training episodes. The best possible mean reward on them is **7.69** (from value iteration).

SARSA first reaches 7.69 or close to it after 3,500 to 5,500 episodes on five seeds.

![Mean evaluation reward over 20,000 training episodes, reaching the optimal 7.69](sarsa_taxi.png)

This is seed 0.

### Watch it learn

https://github.com/user-attachments/assets/1c14babe-2010-4ec5-afc6-252617975e4c

Seven real training episodes that start in the same state: the taxi just above Y, the passenger at B, going to Y. `Q` changes while the taxi drives.


- **Arrows:** the bright arrow is the greedy action. Arrow lengths are a softmax over the `Q` values of all six actions in that state (temperature 1). This is only for the drawing.
- **Colors:** following the arrows from that state never arrives (dark), arrives with a detour (amber) or takes the best route (green).
- **Long episodes:** the first 30 steps play at normal speed, and the rest is sped up.

| Episode | What happens |
| --- | --- |
| 194 | Picks up the passenger, but doesn't deliver within 200 steps |
| 431 | Delivered in 109 steps |
| 878 | Delivered in 56 steps |
| 1,101 | Delivered in 26 steps |
| 1,447 | Delivered in 18 steps |
| 2,181 | Delivered in 15 steps, the best possible route |
| 19,023 | Delivered in 16 steps, with one illegal action |

This is the share of all 400 states where the passenger isn't already at the destination:

| Training episodes (about) | Best route | Arrives, with a detour | Never arrives |
| --- | --- | --- | --- |
| 500 | 26% | 2% | 72% |
| 1,000 | 47% | 2% | 50% |
| 2,000 | 82% | 1% | 17% |
| 5,000 | 98% | 0% | 1% |
| 20,000 | 100% | 0% | 0% |

### Epsilon sweep

![Mean evaluation reward during training for eight values of epsilon](epsilon_sweep.png)

`alpha` is 0.1. Rewards are the mean of seeds 0 to 4. "Near optimal" is the share of evaluations with a reward of at least 7.6.

| Epsilon | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
| --- | --- | --- | --- | --- | --- |
| 0 | -2.37 | 7.69 | 7.69 | 7.69 | 100% |
| 0.01 | -6.44 | 7.69 | 7.69 | 7.69 | 100% |
| 0.03 | -8.06 | 7.69 | 7.69 | 7.69 | 100% |
| 0.1 | -23.22 | 6.06 | 7.69 | 7.69 | 94% |
| 0.2 | -64.85 | -17.72 | -2.53 | 6.07 | 50% |
| 0.3 | -96.67 | -53.61 | -21.60 | -10.89 | 4% |
| 0.5 | -134.96 | -99.27 | -52.11 | -11.23 | 0% |
| 1.0 | -150.79 | -214.00 | -508.05 | -503.88 | 0% |

- Smaller epsilon converges faster

- TD converges two orders of magnitude faster for this problem than MC(~3k steps as opposed to 3M steps)

- Interestingly, we converge even with epsilon zero(greedy policy) in this case. This is because with gamma = 1, if we run into loops during the episode , the q(s,a) for those would be decreased by a factor of -alpha each timestep and the loop would break (since reward is -1)



### Alpha sweep

![Mean evaluation reward during training for eight values of alpha](alpha_sweep.png)

`epsilon` is 0.1.

| Alpha | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
| --- | --- | --- | --- | --- | --- |
| 0.01 | -241.75 | -228.11 | -134.40 | -35.78 | 0% |
| 0.03 | -189.59 | -131.21 | -2.91 | 7.69 | 86% |
| 0.1 | -23.22 | 6.06 | 7.69 | 7.69 | 94% |
| 0.2 | 4.75 | 5.95 | 6.02 | 0.68 | 60% |
| 0.3 | -19.03 | 2.13 | -6.44 | -16.45 | 6% |
| 0.5 | -41.04 | -34.08 | -41.01 | -50.19 | 0% |
| 0.7 | -245.55 | -133.56 | -157.46 | -111.21 | 0% |
| 1.0 | -568.28 | -720.45 | -726.60 | -693.15 | 0% |

- Learning rate alpha has a sweet spot. Too large and it oscillates forever without converging. Too little and it takes its time to converge. Here, 0.1 seems to work best for 20,000 episodes. 
## Lessons

- Learning rate needs to be chosen based on how much experience we can afford to collect. If we have time to collect infinite experience, lower learning rate is better. 

- More exploration in SARSA would mean more bias in the target (since there is a higher chance of picking non-optimal q(s',a')) . This makes the convergence slow. 


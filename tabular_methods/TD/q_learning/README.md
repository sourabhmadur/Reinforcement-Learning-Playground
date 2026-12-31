# Q-learning on Taxi

Q-learning is off-policy temporal-difference (TD) control. It acts epsilon-greedily, but updates `Q` after every step with the highest value in the next state, whichever action it takes next. This runs it on gymnasium's `Taxi-v4`. The environment is described on the [Monte Carlo exploring starts page](../../MC/on_policy_es/README.md#environment).

## Algorithm

From Sutton-Barto

![Q-learning algorithm](algorithm.png)

## Results

Settings: `alpha = 0.1`, `epsilon = 0.1`, `gamma = 1`, 20,000 episodes, and `Q` starts at 0. The policy is evaluated without random actions on the same 100 episodes every 500 training episodes. The best possible mean reward on them is **7.69** (from value iteration).

Q-learning first reaches 7.69 or close to it after 3,000 to 3,500 episodes on five seeds.

![Mean evaluation reward over 20,000 training episodes, reaching the optimal 7.69](q_learning_taxi.png)

This is seed 0.

### Watch it learn

https://github.com/user-attachments/assets/b1671ae5-9f75-4fe1-a278-5706469abf32

Six real training episodes that start in the same state: the taxi in the fourth row and second column, the passenger at B, going to Y. `Q` changes while the taxi drives.


- **Arrows:** the bright arrow is the greedy action. Arrow lengths are a softmax over the `Q` values of all six actions in that state (temperature 1). This is only for the drawing.
- **Colors:** following the arrows from that state never arrives (dark), arrives with a detour (amber) or takes the best route (green).
- **Long episodes:** the first 30 steps play at normal speed, and the rest is sped up.

| Episode | What happens |
| --- | --- |
| 149 | Doesn't reach the passenger within 200 steps |
| 640 | Delivered in 124 steps |
| 866 | Delivered in 53 steps |
| 917 | Delivered in 22 steps |
| 2,071 | Delivered in 14 steps, the best possible route |
| 19,696 | Delivered in 14 steps, the best possible route |

This is the share of all 400 states where the passenger isn't already at the destination:

| Training episodes (about) | Best route | Arrives, with a detour | Never arrives |
| --- | --- | --- | --- |
| 500 | 29% | 0% | 71% |
| 1,000 | 60% | 0% | 40% |
| 2,000 | 90% | 0% | 10% |
| 5,000 | 99% | 1% | 0% |
| 20,000 | 99% | 1% | 0% |

### Epsilon sweep

![Mean evaluation reward during training for eight values of epsilon](epsilon_sweep.png)

`alpha` is 0.1. Rewards are the mean of seeds 0 to 4. "Near optimal" is the share of evaluations with a reward of at least 7.6.

| Epsilon | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
| --- | --- | --- | --- | --- | --- |
| 0 | 2.39 | 7.69 | 7.69 | 7.69 | 100% |
| 0.01 | -0.08 | 7.69 | 7.69 | 7.69 | 100% |
| 0.03 | -3.67 | 7.69 | 7.69 | 7.69 | 100% |
| 0.1 | -0.04 | 7.69 | 7.69 | 7.69 | 100% |
| 0.2 | -0.47 | 7.69 | 7.69 | 7.69 | 100% |
| 0.3 | 2.79 | 7.69 | 7.69 | 7.69 | 100% |
| 0.5 | 2.41 | 7.69 | 7.69 | 7.69 | 100% |
| 1.0 | 6.87 | 0.99 | -10.30 | -12.18 | 40% |

- Unlike SARSA, epsilon barely matters here: every value from 0 to 0.5 converges to 7.69 and stays there. SARSA gets unstable at 0.2 and doesn't settle from 0.3 up. This is because the max in the target ignores the random actions the policy takes. Only epsilon = 1 (fully random) is unstable.

### Alpha sweep

![Mean evaluation reward during training for eight values of alpha](alpha_sweep.png)

`epsilon` is 0.1.

| Alpha | 2,500 episodes | 5,000 | 10,000 | 20,000 | Near optimal in the last 5,000 episodes |
| --- | --- | --- | --- | --- | --- |
| 0.01 | -225.72 | -287.54 | -100.80 | 2.39 | 0% |
| 0.03 | -211.08 | -40.80 | 7.69 | 7.69 | 100% |
| 0.1 | -0.04 | 7.69 | 7.69 | 7.69 | 100% |
| 0.2 | 7.28 | 7.69 | 7.69 | 7.69 | 100% |
| 0.3 | 6.86 | 7.67 | 7.67 | 7.67 | 100% |
| 0.5 | 7.66 | 7.66 | 7.66 | 7.67 | 100% |
| 0.7 | 7.61 | 7.61 | 7.62 | 7.63 | 100% |
| 1.0 | 7.23 | 7.67 | 7.68 | 7.68 | 100% |

- all alpha values from 0.03 up converge to 7.69 or very close to it. 0.01 is too slow to converge in 20,000 episodes. Interestingly, alpha=1 also converges. In this case, the update is same as value iteration with backup coming from bellman optimality equation :

```text
q(s,a) = r + gamma * max_a'(q(s',a'))                            -> bellman optimality backup

q(s,a) = q(s,a) + alpha * (r + gamma * max_a'(q(s',a')) - q(s,a))
       = r + gamma * max_a'(q(s',a'))                            -> same as above, with alpha = 1
```


## Lessons and Observations

- Q learning updates are same as value iteration updates when alpha = 1 and the state transitions in the underlying MDP are deterministic i.e. the next state is fixed if current state and action are fixed. The difference is that Q learning only updates the state-action pairs it visits, while value iteration updates all of them in every sweep.


# Training REINFORCE Monte-Carlo Policy-Gradient Control (episodic) algorithm for Cart Pole environment

# Algorithm

From Sutton-Barto

![Algo](algorithm.png)

# Design choices
- **Policy network:** one hidden layer of 128 units with ReLU. The inputs (4 state values) and output (probability of pushing right) are fixed by the environment. I kept it shallow because deeper networks are harder to train on noisy gradients.
- **Discount factor:** `gamma = 0.99`, raised from `0.9`. I chose it by how many steps ahead the current action should get credit for: `0.9` looks only about 10 steps ahead, while `0.99` looks about 100, which suits episodes of up to 500 steps better.
- **Learning rate:** `alpha = 1e-4`, lowered from `1e-2`. Each update is scaled by the return `G`, which can reach about 100 with `gamma = 0.99` (about 10 with `0.9`), so a large `alpha` makes the steps too big and noisy.

# Problems encountered
- nan of log prob to avoid nan -> clamp the probability output of the policy network between a small epsilon and 1-epsilon
- single episode rewards are too spiky -> averaging of rewards over time to see the trend as single episode rewar

# Results

## Reward over time

![Episode length over training, with the 100-episode average](reinforce_from_scratch_cartpole.png)

## Trained policy in action

![Trained policy balancing the pole for the full 500 steps](reinforce_cartpole.gif)

[Full-quality video (mp4)](reinforce_cartpole.mp4). It comes from a different training run than the plot above. To record it again, run `python reinforce_cartpole_inference.py`.

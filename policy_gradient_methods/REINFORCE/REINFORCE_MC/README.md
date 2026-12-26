# Training REINFORCE Monte-Carlo Policy-Gradient Control (episodic) algorithm for Cart Pole environment

# Algorithm

From Sutton-Barto

![Algo](algorithm.png)

# Some questions that came up during training : 
- what nn to use for the policy network in CartPole environment? how to decide the architecture?  
    -> inputs outputs are fixed. prefer shallower networks as deep networks are harder to train on noisier gradient
- Hyperparams - what learning rate to use, gamma?
-> choose gamma by thinking about problem - how many steps to look ahead to attribute the current action
# Problems encountered
- nan of log prob to avoid nan -> clamp the probability output of the policy network between a small epsilon and 1-epsilon
- single episode rewards are too spiky -> averaging of rewards over time to see the trend as single episode rewar

# Results

## Reward over time

![Episode length over training, with the 100-episode average](reinforce_from_scratch_cartpole.png)

## Trained policy in action

![Trained policy balancing the pole for the full 500 steps](reinforce_cartpole.gif)

[Full-quality video (mp4)](reinforce_cartpole.mp4). It comes from a different training run than the plot above. To record it again, run `python reinforce_cartpole_inference.py`.

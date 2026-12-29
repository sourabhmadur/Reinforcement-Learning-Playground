# Training REINFORCE Monte-Carlo Policy-Gradient Control with baseline (episodic) algorithm for Cart Pole environment

Using a baseline reduces the variance in Monte-Carlo REINFORCE. The baseline used here is a value function approximator. 


## Algorithm

From Sutton-Barto

![REINFORCE with baseline algorithm](algorithm.png)

## Problems encountered
1. Episode length collapse - bug in code 
2. learning rate sensitivity 
    - 1e-3 has wild oscillations and policy doesnt converge and stuck in local optima
    - 1e-5 is too slow to learn anything. 
    - 1e-4 seems to learn optimally but doesnt converge even after 5000 steps as it seems to learn slowly (stuck after 5000 steps) 
        - add cosine annealing to learning rate - doesnt help much - policy is learning too slowly for 3000 steps at lr of 1e-4
        - lr annealing - scale lr based on the difference from optimal number of steps in the episode - stuck at local optima. too noisy as the policy keeps oscillating from the feedback just based on previous 100 episodes
        - increase policy learning rate to 3e-4 - converges in about 2500 steps
        - add cosine annealing and increase lr to 3e-4 - still converges and variance is slightly lower that static lr, although oscillations increased
        - increasing value netwowrk learning rate along with policy network lr doesnt help with convergence of policy 

# Results

![Episode length over training, with the 100-episode average](reinforce_from_scratch_cartpole_baseline.png)

Solved at episode 1407 (100-episode average of at least 475) with `gamma = 0.99`, `alpha_theta = 3e-4`, `alpha_w = 1e-4` and cosine annealing over 6000 episodes.

- The reward climbs a bit more steadily compared to baseline at the same learning rate. 
- Gradient steps are smaller here as we subtract the V term. Thats probably why learning is slower, which made us use a larger lr. 


## Trained policy in action

![Trained policy balancing the pole for 495 steps](reinforce_cartpole_baseline.gif)

[Full-quality video (mp4)](reinforce_cartpole_baseline.mp4). This is the policy from the training run plotted above. It lasts 495 of 500 steps in the video. Over 20 test episodes, always taking the likelier action, it averaged 488 steps (worst 412).

To record it again, run `python reinforce_cartpole_baseline_inference.py`.

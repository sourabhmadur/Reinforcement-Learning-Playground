# Reinforcement Learning from Scratch

## Whats in this repo? 
- RL algorithms implemented from scratch in pytorch.
- Each algorithm with a README file 

# Contents 

1. Policy gradient methods - I implemented the most vanilla policy gradient method, REINFORCE, from scratch to revisit it. On cart pole environment
    - [Monte-Carlo REINFORCE](policy_gradient_methods/REINFORCE/REINFORCE_MC/README.md)
    - [Monte-Carlo REINFORCE with baseline](policy_gradient_methods/REINFORCE/REINFORCE_MC_baseline/README.md)
2. [Tabular methods](tabular_methods/README.md) - On a simple 4x4 grid world and the Taxi environment
    - [Policy iteration](tabular_methods/PI_VI/policy_iteration_gridworld.py)
    - [Value iteration](tabular_methods/PI_VI/value_iteration_gridworld.py)
    - [Monte Carlo control with exploring starts](tabular_methods/MC/on_policy_es/README.md) - on the Taxi environment
    - [Monte Carlo control with an epsilon-soft policy](tabular_methods/MC/on_policy_soft/README.md) - on the Taxi environment
    - [SARSA](tabular_methods/TD/sarsa/README.md) - on the Taxi environment
    - [Q-learning](tabular_methods/TD/q_learning/README.md) - on the Taxi environment

## Reinforce algorithm from scratch for CartPole environment with monte carlo poloicy gradient control

from pathlib import Path

import gymnasium as gym
import torch
import torch.nn as nn
from matplotlib import pyplot as plt 
import numpy as np
import math

class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x)).clamp(1e-6, 1 - 1e-6)

class ValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


N_EPISODES = 6000  # number of episodes to train the policy network

# 0 -> push cart to left , 1 -> push cart to right

gamma = 0.99    
alpha_theta = 3e-4    
alpha_w = 1e-4


cosine_annealing = True
scale_lr_with_reward = False

env = gym.make("CartPole-v1", render_mode=None)  # use render_mode=None for training

def generate_episode(env, policy_network, episode):
    # return <s_t, a_t, G> tuples for the episode
    prev_obs, info = env.reset(seed=42 if episode == 0 else None)
    total_reward = 0
    done = False
    tuples = []
    while not done:
        with torch.no_grad():
            p_right = policy_network(torch.tensor(prev_obs)).clamp(1e-6, 1 - 1e-6)
        action = int(torch.rand(1).item() < p_right)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        tuples.append((prev_obs, action, reward, obs))
        prev_obs = obs

    ret = []
    T = len(tuples)
    for i in range(T):
        s, a, g = tuples[i][0] , tuples[i][1] , tuples[i][2]
        for j in range(i+1,T):
            g+= (gamma**(int(j - i)) * tuples[j][2])
        ret.append((s, a, g))

    return ret


policy_network = PolicyNet() 
value_network = ValueNet()
   

episode_lens = []
delta_avgs = []   # average delta (G - v_hat) of each episode
v_hat_avgs = []   # average v_hat of each episode

prev_episode_len = 10
for episode_num in range(N_EPISODES):
    # compute  loss = (y_i)log(p)  + (1-y_i)*log(1-p) from forward pass 
    # compute G from the discounted future rewards for the episode from that particular time step onwards
    # update parameter vector alpha * (gamma^t) * G * gradient where t is the time step of the current state-action pair
    # compute loss and update policy network

    episode = generate_episode(env, policy_network, episode_num)
    episode_delta_avg = []
    episode_v_hat_avg = []
    learning_rate_scaling_factor = 1
    
    for t, (s, a, G) in enumerate(episode):
        p_right = policy_network(torch.tensor(s))
        # 0-> left . 1->right
        
        log_prob_policy_net = a * torch.log(p_right) + (1-a)*torch.log(1-p_right)
        log_prob_policy_net.backward()

        v_hat = value_network(torch.tensor(s))
        v_hat.backward()

        delta = G - float(v_hat.detach())
        episode_delta_avg.append(delta)
        episode_v_hat_avg.append(float(v_hat.detach()))
        # print(delta)
        if cosine_annealing:
            learning_rate_scaling_factor = math.cos((episode_num/N_EPISODES)*(math.pi/2))
        elif scale_lr_with_reward:
            learning_rate_scaling_factor = math.sin(((500-prev_episode_len) / 500) * (math.pi / 2) ) 
        else:
            learning_rate_scaling_factor = 1

        step_size_theta =  alpha_theta * (gamma**t) * delta * learning_rate_scaling_factor

        step_size_w = alpha_w * delta * learning_rate_scaling_factor

        with torch.no_grad():
            for p in policy_network.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=step_size_theta)

            for p in value_network.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=step_size_w)

        policy_network.zero_grad()
        value_network.zero_grad()

    print(f"episode {episode_num} length : {len(episode)}")
    episode_lens.append(len(episode))
    
    delta_avgs.append(np.mean(episode_delta_avg))
    v_hat_avgs.append(np.mean(episode_v_hat_avg))
    avg = sum(episode_lens[-100:]) / len(episode_lens[-100:])
    prev_episode_len = avg
    if len(episode_lens) >= 100 and avg >= 475:
        print(f"solved at episode {episode_num}")
        break
    


def plot_series(ax, values, title, ylabel, window=100):
    values = np.array(values, dtype=float)
    x = np.arange(len(values))
    ax.scatter(x, values, s=6, color="#8a8a8a", alpha=0.45, linewidths=0, label="one episode")
    if len(values) >= window:
        # average of the last `window` episodes
        avg = np.convolve(values, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], avg, color="#257de0", lw=2, label=f"{window}-episode average")
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_training(episode_lens, delta_avgs, v_hat_avgs, window=100):
    fig, (ax_len, ax_delta, ax_v) = plt.subplots(3, 1, figsize=(10, 11), sharex=True, layout="constrained")

    plot_series(ax_len, episode_lens, "Episode length (= reward, max 500)", "steps", window)
    ax_len.set_ylim(0, 515)
    ax_len.axhline(475, color="#666666", lw=1, ls="--")
    ax_len.text(0, 470, "solved (475)", va="top", color="#666666")
    ax_len.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, markerscale=3)

    plot_series(ax_delta, delta_avgs, "Average delta per episode (G - v_hat)", "delta", window)
    ax_delta.axhline(0, color="#666666", lw=1, ls="--")   # 0 = value network is right on average

    plot_series(ax_v, v_hat_avgs, "Average v_hat per episode (predicted return)", "v_hat", window)
    ax_v.set_xlabel("episode")
    return fig


weights_path = Path(__file__).with_suffix(".pt")   # used by the inference script
torch.save(policy_network.state_dict(), weights_path)
print(f"saved weights to {weights_path}")

fig = plot_training(episode_lens, delta_avgs, v_hat_avgs)
plot_path = Path(__file__).with_suffix(".png")   # saved next to this script
fig.savefig(plot_path, dpi=150)
print(f"saved plot to {plot_path}")
plt.show()

env.close()
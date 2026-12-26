## Reinforce algorithm from scratch for CartPole environment with monte carlo poloicy gradient control

from pathlib import Path

import gymnasium as gym
import torch
import torch.nn as nn
from matplotlib import pyplot as plt 
import numpy as np


class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x)).clamp(1e-6, 1 - 1e-6)


N_EPISODES = 4000  # number of episodes to train the policy network

# 0 -> push cart to left , 1 -> push cart to right
# gamma = 0.9 
# alpha = 1e-2
gamma = 0.99    # was 0.9
alpha = 1e-4    # was 1e-2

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

episode_lens = []


for episode_num in range(N_EPISODES):
    # compute  loss = (y_i)log(p)  + (1-y_i)*log(1-p) from forward pass 
    # compute G from the discounted future rewards for the episode from that particular time step onwards
    # update parameter vector alpha * (gamma^t) * G * gradient where t is the time step of the current state-action pair
    # compute loss and update policy network

    episode = generate_episode(env, policy_network, episode_num)
    episode_loss = 0

    for t, (s, a, G) in enumerate(episode):
        p_right = policy_network(torch.tensor(s))
        # 0-> left . 1->right
        
        loss = a * torch.log(p_right) + (1-a)*torch.log(1-p_right)
        episode_loss += float(loss.detach())
        loss.backward()
        step_size =  alpha * (gamma**t) * G
        with torch.no_grad():
            for p in policy_network.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=step_size)

        policy_network.zero_grad()

    print(f"episode {episode_num} length {len(episode)}, loss {episode_loss}")
    episode_lens.append(len(episode))
    avg = sum(episode_lens[-100:]) / len(episode_lens[-100:])
    if len(episode_lens) >= 100 and avg >= 475:
        print(f"solved at episode {episode_num}")
        break
    



def plot_training(episode_lens, window=100):
    lens = np.array(episode_lens, dtype=float)
    x = np.arange(len(lens))

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    ax.scatter(x, lens, s=6, color="#8a8a8a", alpha=0.45, linewidths=0, label="one episode")
    if len(lens) >= window:
        # average of the last `window` episodes
        avg = np.convolve(lens, np.ones(window) / window, mode="valid")
        ax.plot(x[window - 1:], avg, color="#257de0", lw=2, label=f"{window}-episode average")

    ax.axhline(475, color="#666666", lw=1, ls="--")
    ax.text(0, 470, "solved (475)", va="top", color="#666666")
    ax.set_title("Episode length (= reward, max 500)", loc="left")
    ax.set(xlabel="episode", ylabel="steps", ylim=(0, 515))
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, markerscale=3)
    return fig


weights_path = Path(__file__).with_suffix(".pt")   # used by the inference script
torch.save(policy_network.state_dict(), weights_path)
print(f"saved weights to {weights_path}")

fig = plot_training(episode_lens)
plot_path = Path(__file__).with_suffix(".png")   # saved next to this script
fig.savefig(plot_path, dpi=150)
print(f"saved plot to {plot_path}")
plt.show()

env.close()
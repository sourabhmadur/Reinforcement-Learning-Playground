from pathlib import Path

import gymnasium as gym
import numpy as np

GAMMA = 1
N_EPISODES = 500000
MAX_TRAIN_STEPS = 30                         # cut looping episodes off early (default is 200)
SEED = 0
EPSILON = 0.1
OPTIMAL_REWARD = 7.69                        # best possible on the 100 evaluation episodes (from value iteration)
POLICY_PATH = Path(__file__).with_suffix(".npy")   # used by the inference script



def generate_episode(env, rng, Q):
    """Start from a random state, then follow eps-greedy. Returns [(s, a, G), ...]."""
    env.reset()
    s_t = rng.integers(env.observation_space.n) # random state
    env.unwrapped.s = s_t                # add: puts the env in that state
    a_t = eps_greedy_action_for_state(s_t, Q, rng=rng, epsilon=EPSILON)
    episode_end = False
    transitions = []
    while not episode_end:
        s_next, r_next, terminated, truncated, info = env.step(a_t)
        done = terminated or truncated
        transitions.append((s_t, a_t, r_next, s_next))
        if done:
            episode_end = True
        else:
            s_t = s_next
            a_t = eps_greedy_action_for_state(s_t, Q, rng, EPSILON)

    # Compute first visit returns for state action pairs
    T = len(transitions)
    G = 0
    returns = []
    for t in range(T-1, -1, -1):
        s_t, a_t, r_next, s_next = transitions[t]
        G = GAMMA * G + r_next
        returns.append((s_t, a_t, G))

    return returns[::-1]  # reverse to have chronological order of first visits

def eps_greedy_action_for_state(s, Q, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return int(np.argmax(Q[s]))

def greedy_action_for_policy(Q):
    """Return the deterministic greedy policy for a given Q-function."""
    return np.argmax(Q, axis=1)


# ---------- On-policy MC control with epsilon-soft policies ----------

def mc_eps_soft(env, eval_env, rng):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_states, n_actions))
    N = np.zeros((n_states, n_actions))      # number of returns averaged into Q(s,a)
    eval_rewards = []
    best_reward = -np.inf
    for episode_num in range(N_EPISODES):
        returns = generate_episode(env, rng, Q)
        visited = set()
        for s_t, a_t, G in returns:
            if (s_t, a_t) not in visited:
                visited.add((s_t, a_t))
                N[s_t, a_t] += 1
                Q[s_t, a_t] += (G - Q[s_t, a_t]) / N[s_t, a_t] # iterative avg computation
        if episode_num % 5000 == 0:
            pi_eval = greedy_action_for_policy(Q)
            eval_reward = evaluate(eval_env, pi_eval)
            print(f"Evaluation reward after episode {episode_num}: {eval_reward}")
            eval_rewards.append((episode_num, eval_reward))
            # save the best policy so far (an optimal policy scores 7.69 on the 100 evaluation episodes, from value iteration)
            if eval_reward > best_reward:
                best_reward = eval_reward
                np.save(POLICY_PATH, pi_eval)
                print(f"saved policy to {POLICY_PATH.name}")
    # end of episode loop

    return greedy_action_for_policy(Q), Q, eval_rewards


# ---------- Evaluation ----------

def evaluate(env, pi, n_episodes=100):
    """Run the policy from normal starts and return its mean reward."""
    total_reward = 0
    for i in range(n_episodes):
        state, info = env.reset(seed=SEED + i)   # same starts every time, so scores are comparable
        done = False
        episode_reward = 0
        while not done:
            action = pi[state]
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        total_reward += episode_reward
    return total_reward / n_episodes


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    env = gym.make("Taxi-v4", max_episode_steps=MAX_TRAIN_STEPS)
    eval_env = gym.make("Taxi-v4")           # episodes are cut off after 200 steps
    env.reset(seed=SEED)

    pi_opt, Q_opt, eval_rewards = mc_eps_soft(env, eval_env, rng)

    # plot of evaluation reward over training: the whole run, and zoomed in near the optimum
    import matplotlib.pyplot as plt
    episodes, rewards = zip(*eval_rewards)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, title in zip(axes, ["Whole run", "Zoomed in near the optimum"]):
        ax.plot(episodes, rewards, color="#257de0", lw=2, label="learned policy")
        ax.axhline(OPTIMAL_REWARD, color="#666666", lw=1, ls="--", label=f"optimal ({OPTIMAL_REWARD})")
        ax.set_title(title, loc="left")
        ax.set(xlabel="training episode", ylabel="mean reward (100 episodes)")
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(-10, 10)
    axes[1].legend(loc="lower right", frameon=False)
    plot_path = Path(__file__).with_suffix(".png")   # saved next to this script
    fig.savefig(plot_path, dpi=150)
    print(f"saved plot to {plot_path.name}")
    plt.show()

    env.close()
    eval_env.close()

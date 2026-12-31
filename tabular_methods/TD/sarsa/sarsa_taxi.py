from pathlib import Path

import gymnasium as gym
import numpy as np

GAMMA = 1
ALPHA = 0.1                                  # step size
EPSILON = 0.1
N_EPISODES = 20_000
EVAL_EVERY = 500
SEED = 0
OPTIMAL_REWARD = 7.69                        # best possible on the 100 evaluation episodes (from value iteration)
POLICY_PATH = Path(__file__).with_suffix(".npy")


def eps_greedy_action_for_state(s, Q, rng, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return int(np.argmax(Q[s]))


def get_greedy_policy(Q):
    """Return the deterministic greedy policy for a given Q-function."""
    return np.argmax(Q, axis=1)


# ---------- SARSA (on-policy TD control) ----------

def run_episode(env, rng, Q):
    """Run one training episode and update Q in place after every step."""
    s, info = env.reset()

    # TODO: choose the first action
    a = eps_greedy_action_for_state(s, Q, rng, EPSILON)

    # TODO: loop until the episode ends (terminated or truncated)
    #   - take the action
    while True:
        s_next, reward, terminated, truncated, info = env.step(a)
        done = terminated or truncated
        if done:
            Q[s, a] += ALPHA * (reward - Q[s, a])
            break
        a_next = eps_greedy_action_for_state(s_next, Q, rng, EPSILON)
        Q[s, a] += ALPHA * (reward + GAMMA * Q[s_next, a_next] - Q[s, a])
        s, a = s_next, a_next
    return Q


def sarsa(env, eval_env, rng):
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_states, n_actions))
    eval_rewards = []
    best_reward = -np.inf
    for episode_num in range(1, N_EPISODES + 1):
        run_episode(env, rng, Q)
        if episode_num % EVAL_EVERY == 0:
            pi_eval = get_greedy_policy(Q)
            eval_reward = evaluate(eval_env, pi_eval)
            print(f"Evaluation reward after episode {episode_num}: {eval_reward}")
            eval_rewards.append((episode_num, eval_reward))
            if eval_reward > best_reward:    # save the best policy so far
                best_reward = eval_reward
                np.save(POLICY_PATH, pi_eval)
                print(f"saved policy to {POLICY_PATH.name}")

    return get_greedy_policy(Q), Q, eval_rewards


# ---------- Evaluation ----------

def evaluate(env, pi, n_episodes=100):
    """Run the policy from normal starts and return its mean reward."""
    total_reward = 0
    for i in range(n_episodes):
        state, info = env.reset(seed=SEED + i)   # same starts every time, so scores are comparable
        done = False
        while not done:
            state, reward, terminated, truncated, info = env.step(pi[state])
            done = terminated or truncated
            total_reward += reward
    return total_reward / n_episodes


def plot_rewards(eval_rewards):
    """Evaluation reward over training: the whole run, and zoomed in near the optimum."""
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


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    env = gym.make("Taxi-v4")                # episodes are cut off after 200 steps
    eval_env = gym.make("Taxi-v4")
    env.reset(seed=SEED)

    pi_opt, Q_opt, eval_rewards = sarsa(env, eval_env, rng)
    plot_rewards(eval_rewards)

    env.close()
    eval_env.close()

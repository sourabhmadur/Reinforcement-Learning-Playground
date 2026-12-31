## Sweeps over epsilon and alpha (step size) for the TD methods on Taxi
# Run: python sweep_analysis.py sarsa (or q_learning). Trains with run_episode from the method's own script. Takes about a minute.

import importlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
METHODS = ["sarsa", "q_learning"]
sys.path += [str(HERE / method) for method in METHODS]
OPTIMAL_REWARD = 7.69                        # best possible on the 100 evaluation episodes (from value iteration)
ALPHA, EPSILON = 0.1, 0.1                    # the values in the training script, kept fixed while the other one is swept
ALPHAS = [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
EPSILONS = [0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0]
SEEDS = [0, 1, 2, 3, 4]
N_EPISODES, EVAL_EVERY = 20_000, 500
NEAR_OPTIMAL = 7.6                           # an optimal policy scores 7.69
COLORS = ["#9ecae1", "#4292c6", "#08306b", "#2a8a3e", "#e6a700", "#d9731a", "#c62828", "#777777"]


def train(setting):
    """Evaluation reward every EVAL_EVERY episodes for one (method, alpha, epsilon, seed)."""
    method, alpha, epsilon, seed = setting
    script = importlib.import_module(f"{method}_taxi")
    script.ALPHA, script.EPSILON = alpha, epsilon
    rng = np.random.default_rng(seed)
    env, eval_env = gym.make("Taxi-v4"), gym.make("Taxi-v4")
    env.reset(seed=seed)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    rewards = []
    for episode_num in range(1, N_EPISODES + 1):
        script.run_episode(env, rng, Q)
        if episode_num % EVAL_EVERY == 0:
            rewards.append(script.evaluate(eval_env, script.get_greedy_policy(Q)))
    return rewards


def print_table(name, values, runs):
    at = lambda episode: episode // EVAL_EVERY - 1
    print(f"\n{name:>7} | mean reward at 2,500 | 5,000 | 10,000 | 20,000 | last 5,000 episodes: mean, near-optimal evaluations"
          " | first near-optimal episode per seed")
    for value in values:
        r = np.array(runs[value])
        last = r[:, at(15_500):]
        first = [next((int(i + 1) * EVAL_EVERY for i in np.flatnonzero(seed >= NEAR_OPTIMAL)), None) for seed in r]
        print(f"{value:>7} | " + " | ".join(f"{r[:, at(e)].mean():8.2f}" for e in (2_500, 5_000, 10_000, 20_000)),
              f"| {last.mean():8.2f}, {100 * (last >= NEAR_OPTIMAL).mean():3.0f}% | {first}")


def plot_sweep(name, values, runs, path):
    episodes = np.arange(1, N_EPISODES // EVAL_EVERY + 1) * EVAL_EVERY / 1000
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), layout="constrained")
    for ax, ylim, title in zip(axes, [(-420, 25), (-12, 9)], [f"Mean of {len(SEEDS)} seeds", "Zoomed in near the optimum"]):
        for value, color in zip(values, COLORS):
            ax.plot(episodes, np.mean(runs[value], axis=0), color=color, lw=1.8, label=f"{name} {value}")
        ax.axhline(OPTIMAL_REWARD, color="#666666", lw=1, ls="--", label=f"optimal ({OPTIMAL_REWARD})")
        ax.set_title(title, loc="left")
        ax.set(xlabel="training episodes (thousands)", ylabel="mean reward (100 episodes)", ylim=ylim)
        ax.grid(axis="y", color="#e7e7e7", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(path, dpi=150)
    print(f"saved {path.name}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in METHODS:
        sys.exit(f"usage: python sweep_analysis.py {'|'.join(METHODS)}")
    method = sys.argv[1]
    settings = sorted({(method, ALPHA, e, s) for e in EPSILONS for s in SEEDS} | {(method, a, EPSILON, s) for a in ALPHAS for s in SEEDS})
    with ProcessPoolExecutor(max_workers=9) as pool:
        results = dict(zip(settings, pool.map(train, settings)))
    by_epsilon = {e: [results[method, ALPHA, e, s] for s in SEEDS] for e in EPSILONS}
    by_alpha = {a: [results[method, a, EPSILON, s] for s in SEEDS] for a in ALPHAS}
    print_table("epsilon", EPSILONS, by_epsilon)
    print_table("alpha", ALPHAS, by_alpha)
    plot_sweep("epsilon", EPSILONS, by_epsilon, HERE / method / "epsilon_sweep.png")
    plot_sweep("alpha", ALPHAS, by_alpha, HERE / method / "alpha_sweep.png")

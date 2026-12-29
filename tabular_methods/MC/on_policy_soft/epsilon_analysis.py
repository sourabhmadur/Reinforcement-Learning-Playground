## Analysis of epsilon-soft Monte Carlo control on Taxi: epsilon sweep, longer training and what the policy looks like
# Same algorithm as on_policy_mc_control_taxi_first_visit_soft_policy.py, but it looks up Taxi's transitions in a table
# instead of calling env.step, which is several times faster. The same seed gives the same scores as the training script.

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
EPSILONS = [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
SEEDS = [0, 1, 2]
SWEEP_EPISODES = 500_000
LONG_EPISODES = 4_000_000
LONG_EPSILON = 0.1                           # the value used in the training script
MAX_TRAIN_STEPS = 30
EVAL_EVERY = 5_000
OPTIMAL_REWARD = 7.69                        # best possible on the 100 evaluation episodes (from value iteration)

env = gym.make("Taxi-v4").unwrapped
N_STATES, N_ACTIONS = 500, 6
# MODEL[s][a] = (next state, reward, terminated). Taxi is deterministic, so there is one outcome per action
MODEL = [[env.P[s][a][0][1:] for a in range(N_ACTIONS)] for s in range(N_STATES)]
EVAL_STARTS = [int(env.reset(seed=i)[0]) for i in range(100)]


def rollout(pi, s, max_steps=200):
    """Follow pi from s. Returns [(s, a, r), ...] and whether the passenger was delivered."""
    steps = []
    for _ in range(max_steps):
        s_next, r, terminated = MODEL[s][pi[s]]
        steps.append((s, pi[s], r))
        if terminated:
            return steps, True
        s = s_next
    return steps, False


def evaluate(pi):
    """Mean reward over the 100 evaluation episodes."""
    return sum(r for s in EVAL_STARTS for _, _, r in rollout(pi, s)[0]) / len(EVAL_STARTS)


def greedy(Q):
    return [q.index(max(q)) for q in Q]


def train(epsilon, seed, n_episodes, snapshot_at=()):
    rng = np.random.default_rng(seed)
    Q = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
    N = [[0] * N_ACTIONS for _ in range(N_STATES)]
    history, snapshots = [], {}
    for episode_num in range(n_episodes):
        s = int(rng.integers(N_STATES))
        steps = []
        for _ in range(MAX_TRAIN_STEPS):
            if rng.random() < epsilon:
                a = int(rng.integers(N_ACTIONS))
            else:
                a = Q[s].index(max(Q[s]))
            s_next, r, terminated = MODEL[s][a]
            steps.append((s, a, r))
            if terminated:
                break
            s = s_next
        G, first_visit = 0, {}
        for s, a, r in reversed(steps):
            G += r
            first_visit[s, a] = G            # going backwards, so the earliest visit is written last
        for (s, a), G in first_visit.items():
            N[s][a] += 1
            Q[s][a] += (G - Q[s][a]) / N[s][a]
        if episode_num % EVAL_EVERY == 0:
            history.append((episode_num, evaluate(greedy(Q))))
        if episode_num in snapshot_at:
            snapshots[episode_num] = greedy(Q)
    return {"epsilon": epsilon, "seed": seed, "history": history, "snapshots": snapshots, "Q": Q, "N": N}


def epsilon_soft_limit(epsilon):
    """Greedy policy of the best possible epsilon-soft policy, found with value iteration (no step limit)."""
    s_next = np.array([[m[0] for m in row] for row in MODEL])
    reward = np.array([[m[1] for m in row] for row in MODEL], dtype=float)
    alive = np.array([[not m[2] for m in row] for row in MODEL])
    V = np.zeros(N_STATES)
    while True:
        Q = reward + alive * V[s_next]
        V_new = (1 - epsilon) * Q.max(axis=1) + epsilon * Q.mean(axis=1)
        if np.abs(V_new - V).max() < 1e-10:
            return np.argmax(np.round(Q, 6), axis=1).tolist()
        V = V_new


# ---------- Plots ----------

def style(ax, title, xlabel, ylabel="mean reward (100 episodes)"):
    ax.set_title(title, loc="left")
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_sweep(runs):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), layout="constrained")
    colors = ["#9ecae1", "#4292c6", "#08306b", "#2a8a3e", "#e6a700", "#d9731a", "#c62828", "#777777"]
    for ax, ylim, title in zip(axes, [(-210, 20), (0, 8)], ["Mean of 3 seeds", "Zoomed in near the optimum"]):
        for epsilon, color in zip(EPSILONS, colors):
            curves = [r["history"] for r in runs if r["epsilon"] == epsilon]
            x = [e / 1000 for e, _ in curves[0]]
            y = np.mean([[r for _, r in c] for c in curves], axis=0)
            ax.plot(x, y, color=color, lw=1.8, label=f"epsilon {epsilon}")
        ax.axhline(OPTIMAL_REWARD, color="#666666", lw=1, ls="--", label=f"optimal ({OPTIMAL_REWARD})")
        style(ax, title, "training episodes (thousands)")
        ax.set_ylim(ylim)
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(HERE / "epsilon_sweep.png", dpi=150)


def plot_longer_training(runs):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for run, color in zip(runs, ["#257de0", "#d9731a", "#7a4fb5"]):
        ax.plot([e / 1e6 for e, _ in run["history"]], [r for _, r in run["history"]],
                color=color, lw=1.8, label=f"seed {run['seed']}")
    ax.axhline(OPTIMAL_REWARD, color="#666666", lw=1, ls="--", label=f"optimal ({OPTIMAL_REWARD})")
    ax.axvline(0.5, color="#aaaaaa", lw=1, ls=":")
    ax.text(0.53, 4.1, "500k: where the\ntraining script stops", color="#666666", fontsize=9)
    style(ax, f"Longer training with epsilon {LONG_EPSILON}", "training episodes (millions)")
    ax.set_ylim(4, 8)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(HERE / "longer_training.png", dpi=150)


def plot_policies(policies):
    """Draw each policy for the first evaluation episode's passenger and destination."""
    row0, col0, passenger, destination = (int(x) for x in env.decode(EVAL_STARTS[0]))
    walls = env.desc.astype(str)
    fig, axes = plt.subplots(1, len(policies), figsize=(4.4 * len(policies), 5), layout="constrained")
    for ax, (title, pi) in zip(axes, policies.items()):
        for i in range(6):
            ax.plot([i, i], [0, 5], color="#e2e2e2", lw=0.8, zorder=0)
            ax.plot([0, 5], [i, i], color="#e2e2e2", lw=0.8, zorder=0)
        for i, (row, col) in enumerate(env.locs):
            ax.add_patch(plt.Rectangle((col, row), 1, 1, color=["#ca665c", "#98b86e", "#e8c458", "#7496c6"][i],
                                       alpha=0.45, lw=0, zorder=0))
            role = " passenger" if i == passenger else " destination" if i == destination else ""
            ax.text(col + 0.06, row + 0.24, "RGYB"[i] + role, fontsize=7)
        for row in range(5):
            for col in range(5):
                if col < 4 and walls[row + 1][2 * col + 2] == "|":
                    ax.plot([col + 1] * 2, [row, row + 1], color="#222222", lw=3)
                s = int(env.encode(row, col, passenger, destination))
                a, x, y = pi[s], col + 0.5, row + 0.55
                if a < 4:
                    dx, dy = [(0, 0.3), (0, -0.3), (0.3, 0), (-0.3, 0)][a]
                    color = "#d9731a" if MODEL[s][a][0] == s else "#257de0"
                    ax.annotate("", (x + dx, y + dy), (x - dx, y - dy),
                                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8))
                else:
                    ax.text(x, y, "pick up" if a == 4 else "drop off", ha="center", va="center", fontsize=8,
                            weight="bold", color="#c62828" if MODEL[s][a][1] == -10 else "#2a8a3e")
        ax.add_patch(plt.Rectangle((col0 + 0.04, row0 + 0.04), 0.92, 0.92, fill=False, ec="#222222", lw=1.5, ls="--"))
        steps, delivered = rollout(pi, EVAL_STARTS[0])
        ax.set(xlim=(0, 5), ylim=(5, 0), aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(f"from the dashed cell: reward {sum(r for _, _, r in steps)}, "
                      + ("delivered" if delivered else "never delivered"))
        for spine in ax.spines.values():
            spine.set(color="#222222", lw=3)
    fig.suptitle("Greedy policy while the passenger is waiting.  Blue: moves   Orange: drives into a wall   "
                 "Red: illegal action (-10)   Green: correct pickup", fontsize=10)
    fig.savefig(HERE / "policy_during_training.png", dpi=140)


SNAPSHOTS = [5_000, 50_000, 495_000]


def run_all():
    with ProcessPoolExecutor(max_workers=8) as pool:
        # longest jobs first
        long_jobs = [pool.submit(train, LONG_EPSILON, seed, LONG_EPISODES + 1, SNAPSHOTS) for seed in SEEDS]
        sweep_jobs = [pool.submit(train, epsilon, seed, SWEEP_EPISODES + 1) for epsilon in EPSILONS for seed in SEEDS]
        return [j.result() for j in sweep_jobs], [j.result() for j in long_jobs]


if __name__ == "__main__":
    sweep_runs, long_runs = run_all()

    print("epsilon  mean reward after 500,000 episodes per seed   best epsilon-soft policy, acting greedily")
    for epsilon in EPSILONS:
        final = [r["history"][-1][1] for r in sweep_runs if r["epsilon"] == epsilon]
        print(f"{epsilon:<8} {final}   {evaluate(epsilon_soft_limit(epsilon)):.2f}")
    print("longer training:")
    for run in long_runs:
        print(run["seed"], [(e, r) for e, r in run["history"] if e in (500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000)])

    plot_sweep(sweep_runs)
    plot_longer_training(long_runs)
    plot_policies({f"After {n:,} episodes": long_runs[0]["snapshots"][n] for n in SNAPSHOTS})
    print("saved epsilon_sweep.png, longer_training.png and policy_during_training.png")

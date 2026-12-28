"""Draws the policy after each policy improvement step and saves the steps as a GIF.

Run: python policy_iteration_visualization.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                        # draw to memory, no window needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from policy_iteration_gridworld import GOAL, MOVES, N, STATES, THETA, policy_evaluation, policy_improvement

OUTPUT = Path(__file__).with_name("policy_iteration_evolution.gif")
FRAME_MS = 2000
LAST_FRAME_MS = 4000

CHANGED = "#ffe3a3"                          # states whose action probabilities just changed
UNCHANGED = "#ffffff"
TERMINAL = "#bfe3c5"
INK = "#1f2933"


def record_policies():
    """Same loop as policy_iteration(), but keeps every (policy, value of that policy):
    first the random policy, then the policy after each improvement step."""
    pi = np.full((N * N, 4), 0.25)
    history = []
    while True:
        V = policy_evaluation(pi)
        history.append((pi, V))
        pi_new = policy_improvement(V)
        if np.max(abs(pi_new - pi)) < THETA:
            history.append((pi_new, V))      # policy didn't change, so V is still its value
            return history
        pi = pi_new


def draw_policy(pi, V, changed, title, subtitle):
    """Returns one frame: arrows are the actions with pi(a|s) > 0, numbers are V(s) under pi."""
    fig, ax = plt.subplots(figsize=(6, 6.9), dpi=100)
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.09, top=0.87)

    for s in STATES:
        row, col = divmod(s, N)
        color = TERMINAL if s == GOAL else CHANGED if changed[s] else UNCHANGED
        ax.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=color, edgecolor=INK, linewidth=1.2))
        ax.text(col + 0.06, row + 0.06, f"{V[s]:.0f}", ha="left", va="top", fontsize=11, color=INK)

        x, y = col + 0.5, row + 0.54
        if s == GOAL:
            ax.text(x, y, "G", ha="center", va="center", fontsize=26, weight="bold", color=INK)
            continue
        for a, (dr, dc) in enumerate(MOVES):
            if pi[s][a] > 0:
                ax.annotate("", xy=(x + 0.33 * dc, y + 0.33 * dr), xytext=(x, y),
                            arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=2,
                                            mutation_scale=16, shrinkA=0, shrinkB=0))

    ax.set_xlim(-0.02, N + 0.02)
    ax.set_ylim(N + 0.02, -0.02)             # row 0 at the top
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.5, 0.95, title, ha="center", va="center", fontsize=17, weight="bold", color=INK)
    fig.text(0.5, 0.905, subtitle, ha="center", va="center", fontsize=13, color=INK)
    fig.text(0.5, 0.045, "Yellow: policy changed in this step.  Number: state value under this policy.",
             ha="center", va="center", fontsize=11, color=INK)

    fig.canvas.draw()
    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
    plt.close(fig)
    return frame


def make_frames(history):
    frames = []
    for k, (pi, V) in enumerate(history):
        if k == 0:
            changed = np.zeros(N * N, dtype=bool)
            title, subtitle = "Start", "Random policy: all 4 actions equally likely"
        else:
            changed = ~np.isclose(pi, history[k - 1][0]).all(axis=1)
            changed[GOAL] = False            # terminal state, its action doesn't matter
            title = f"After policy improvement {k}"
            n_changed = changed.sum()
            subtitle = f"{n_changed} of {N * N - 1} states changed" if n_changed else "No change: policy is stable, stop"
        frames.append(draw_policy(pi, V, changed, title, subtitle))
    return frames


if __name__ == "__main__":
    frames = make_frames(record_policies())
    durations = [FRAME_MS] * (len(frames) - 1) + [LAST_FRAME_MS]
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {len(frames)} frames to {OUTPUT}")

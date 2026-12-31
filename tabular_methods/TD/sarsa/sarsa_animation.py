## Animate how SARSA learns one Taxi ride: the same trip, replayed as training goes on
# Trains with run_episode from sarsa_taxi.py and draws with the Monte Carlo animation code. Needs ffmpeg.
# The README video is uploaded to GitHub by hand, because GitHub shows no player for videos in the repo.

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np

import sarsa_taxi as sarsa

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "MC"))
import learning_animation as animation

animation.TITLES["sarsa"] = "TEMPORAL DIFFERENCE  \u00b7  SARSA"
animation.N_EPISODES = sarsa.N_EPISODES
animation.MAX_TRAIN_STEPS = 200
START_CELL = (3, 0)                          # the ride: from B to Y, with the taxi starting just above Y
animation.START_STATE = int(animation.env.encode(*START_CELL, animation.PASSENGER, animation.DESTINATION))
MILESTONES = [0, 400, 800, 1_100, 1_400, 2_100, 19_000]              # shows the first episode of the ride after each


def snapshot(Q):
    return animation.snapshot(Q.argmax(axis=1).tolist(), Q)


class RecordingRng:
    """Passes random numbers through, and notes which actions were random."""
    def __init__(self, rng):
        self.rng, self.random_actions = rng, []

    def random(self):
        self.random_actions.append(False)
        return self.rng.random()

    def integers(self, n):
        self.random_actions[-1] = True
        return self.rng.integers(n)


class RecordingEnv(gym.Wrapper):
    """Notes every step, and the policy and values at that moment (before the step's own update)."""
    def __init__(self, env, Q):
        super().__init__(env)
        self.Q = Q

    def reset(self, **kwargs):
        self.state, info = self.env.reset(**kwargs)
        self.start, self.steps, self.snapshots = int(self.state), [], []
        return self.state, info

    def step(self, action):
        self.snapshots.append(snapshot(self.Q) if self.start == animation.START_STATE else None)
        result = self.env.step(action)
        self.steps.append((int(self.state), int(action), int(result[1])))
        self.state, self.delivered = result[0], result[2]
        return result


def train():
    """The same run as sarsa_taxi.py, recording the episodes to show and policies in between."""
    Q = np.zeros((animation.N_STATES, animation.N_ACTIONS))
    rng = RecordingRng(np.random.default_rng(sarsa.SEED))
    env = RecordingEnv(gym.make("Taxi-v4"), Q)
    env.reset(seed=sarsa.SEED)
    keep = {int(e) for e in np.geomspace(1, sarsa.N_EPISODES, 160)}
    waiting, scenes, policies = list(MILESTONES), [], {}
    for episode_num in range(1, sarsa.N_EPISODES + 1):
        rng.random_actions = []
        before = Q.copy()
        sarsa.run_episode(env, rng, Q)
        if waiting and episode_num >= waiting[0] and env.start == animation.START_STATE:
            waiting.pop(0)
            steps = [(*step, random) for step, random in zip(env.steps, rng.random_actions)]
            during = env.snapshots[1:] + [snapshot(Q)]        # after each step's update
            scenes.append(dict(episode=episode_num, steps=steps, before=snapshot(before), after=snapshot(Q),
                               during=during, delivered=env.delivered))
        if episode_num in keep:
            policies[episode_num] = snapshot(Q)
    return scenes, policies, Q


if __name__ == "__main__":
    scenes, policies, _ = train()
    with ProcessPoolExecutor(max_workers=10) as pool:
        animation.render(pool, "sarsa", scenes, policies, HERE / "learning_animation")

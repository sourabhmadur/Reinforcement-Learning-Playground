## Run the saved epsilon-soft Monte Carlo policy on Taxi and save a GIF of it
# Needs on_policy_mc_control_taxi_first_visit_soft_policy.npy (written by the training script).

from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
POLICY = HERE / "on_policy_mc_control_taxi_first_visit_soft_policy.npy"
GIF = HERE / "on_policy_mc_control_taxi_soft_policy.gif"

N_EPISODES = 10
SEED = 0
FRAME_MS = 250
END_MS = 1000                                # pause on the last frame of each episode


def add_caption(frame, text):
    image = Image.fromarray(frame)
    canvas = Image.new("RGB", (image.width, image.height + 30), "white")
    canvas.paste(image, (0, 30))
    ImageDraw.Draw(canvas).text((8, 5), text, fill="black", font=ImageFont.load_default(size=16))
    return canvas


env = gym.make("Taxi-v4", render_mode="rgb_array")
pi = np.load(POLICY)
frames, durations, rewards = [], [], []

for i in range(N_EPISODES):
    state, _ = env.reset(seed=SEED + i)
    total_reward, done = 0, False
    while True:
        # gymnasium draws the taxi yellow when empty and green when the passenger is in it
        on_board = env.unwrapped.decode(state)[2] == 4
        caption = f"Episode {i + 1}/{N_EPISODES}   reward {total_reward}" + ("   passenger on board" if on_board else "")
        frames.append(add_caption(env.render(), caption))
        durations.append(END_MS if done else FRAME_MS)
        if done:
            break
        state, reward, terminated, truncated, _ = env.step(int(pi[state]))
        total_reward += reward
        done = terminated or truncated
    rewards.append(total_reward)
    print(f"episode {i + 1}: reward {total_reward}, {'delivered' if terminated else 'cut off'}")

env.close()
print(f"mean reward over {N_EPISODES} episodes: {np.mean(rewards):.2f}")

frames[0].save(GIF, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
print(f"saved {GIF.name}")

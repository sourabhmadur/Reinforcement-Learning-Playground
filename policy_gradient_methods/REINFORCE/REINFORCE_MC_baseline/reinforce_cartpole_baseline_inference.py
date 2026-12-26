## Run the trained REINFORCE-with-baseline policy on CartPole and save a video of it
# Needs reinforce_from_scratch_cartpole_baseline.pt (written by the training script) and ffmpeg.

import subprocess
from pathlib import Path

import gymnasium as gym
import torch
import torch.nn as nn

HERE = Path(__file__).parent
WEIGHTS = HERE / "reinforce_from_scratch_cartpole_baseline.pt"
MP4 = HERE / "reinforce_cartpole_baseline.mp4"
GIF = HERE / "reinforce_cartpole_baseline.gif"   # GitHub shows GIFs inline in markdown

N_EVAL_EPISODES = 20
VIDEO_SEED = 0


class PolicyNet(nn.Module):   # must match the network in the training script
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.sigmoid(self.fc2(x))


def run_episode(env, policy, seed, record=False):
    obs, _ = env.reset(seed=seed)
    frames = [env.render()] if record else []
    total_reward, done = 0.0, False
    while not done:
        with torch.no_grad():
            p_right = policy(torch.tensor(obs)).item()
        action = int(p_right > 0.5)   # take the likelier action instead of sampling
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated
        if record:
            frames.append(env.render())
    return total_reward, frames


def save_video(frames, fps):
    height, width, _ = frames[0].shape
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(MP4)],
        input=b"".join(f.tobytes() for f in frames), check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(MP4),
         "-vf", "fps=25,scale=480:-1,split[a][b];[a]palettegen[p];[b][p]paletteuse", str(GIF)],
        check=True)


policy = PolicyNet()
policy.load_state_dict(torch.load(WEIGHTS, weights_only=True))
policy.eval()

env = gym.make("CartPole-v1")
scores = [run_episode(env, policy, seed=1000 + i)[0] for i in range(N_EVAL_EPISODES)]
env.close()
print(f"{N_EVAL_EPISODES} episodes: average reward {sum(scores) / len(scores):.1f}, worst {min(scores):.0f}")

env = gym.make("CartPole-v1", render_mode="rgb_array")
reward, frames = run_episode(env, policy, seed=VIDEO_SEED, record=True)
save_video(frames, env.metadata["render_fps"])
env.close()
print(f"video episode reward: {reward:.0f}")
print(f"saved {MP4.name} and {GIF.name}")

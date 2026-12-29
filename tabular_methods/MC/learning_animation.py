## Animate how both on-policy Monte Carlo methods learn one Taxi ride: the same trip, replayed as training goes on
# Trains exploring starts and epsilon-soft with the same updates and random numbers as their training scripts, but looks
# up Taxi's transitions in a table instead of calling env.step. Needs ffmpeg. Saves a GIF and an MP4 in each folder.

import math
import subprocess
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent
SEED = 0
EPSILON = 0.1
N_EPISODES = 500_000
MAX_TRAIN_STEPS = 30

START_CELL, PASSENGER, DESTINATION = (2, 2), 3, 2     # the ride: from B to Y, with the taxi starting in the middle
# the first training episode of this ride at or after each of these is shown
MILESTONES = [0, 1_000, 5_000, 20_000, 50_000, 100_000, 200_000, 490_000]

FPS = 24
STEP_SECONDS = (0.17, 0.32)                  # fastest and slowest time per step
EPISODE_SECONDS = 5.2                        # long episodes speed up to fit, within the limits above
INTRO, RESULT, LEARN, HOLD, FORWARD = 0.7, 0.9, 0.8, 1.0, 2.0     # seconds for each part of a scene
FORWARD_SNAPSHOTS = 10

env = gym.make("Taxi-v4").unwrapped
N_STATES, N_ACTIONS, IN_TAXI = 500, 6, 4
MODEL = [[env.P[s][a][0][1:] for a in range(N_ACTIONS)] for s in range(N_STATES)]   # (next state, reward, terminated)
DECODED = [tuple(int(x) for x in env.decode(s)) for s in range(N_STATES)]           # (row, col, passenger, destination)
VALID = [s for s in range(N_STATES) if DECODED[s][2] != DECODED[s][3]]
START_STATE = int(env.encode(*START_CELL, PASSENGER, DESTINATION))
WALLS = [(r, c) for r in range(5) for c in range(4) if env.desc.astype(str)[r + 1][2 * c + 2] == "|"]
STEP = [(0, 1), (0, -1), (1, 0), (-1, 0)]    # south, north, east, west as (dx, dy), with y pointing down
NEVER, DETOUR, OPTIMAL = 0, 1, 2


# ---------- Training ----------

def train(method, snapshot_at=()):
    """Train and record the episodes to show, and policies in between for the fast-forward."""
    rng = np.random.default_rng(SEED)
    Q = [[0.0] * N_ACTIONS for _ in range(N_STATES)]
    N = [[0] * N_ACTIONS for _ in range(N_STATES)]
    pi = [int(a) for a in rng.integers(N_ACTIONS, size=N_STATES)] if method == "es" else [0] * N_STATES
    policies = {}                            # policies at evenly spread episodes on a log scale
    keep = {int(e) for e in np.geomspace(1, N_EPISODES - 1, 160)} | set(snapshot_at)
    waiting, scenes = list(MILESTONES), []

    for episode_num in range(N_EPISODES):
        s = start_state = int(rng.integers(N_STATES))
        if method == "es":
            a, random = int(rng.integers(N_ACTIONS)), True
        steps = []
        for _ in range(MAX_TRAIN_STEPS):
            if method == "soft":
                random = bool(rng.random() < EPSILON)
                a = int(rng.integers(N_ACTIONS)) if random else pi[s]
            s_next, r, terminated = MODEL[s][a]
            steps.append((s, a, r, random))
            if terminated:
                break
            s = s_next
            if method == "es":
                a, random = pi[s], False

        show = bool(waiting) and episode_num >= waiting[0] and start_state == START_STATE
        before = pi[:] if show else None
        G, first_visit = 0, {}
        for s, a, r, _ in reversed(steps):
            G += r
            first_visit[s, a] = G            # going backwards, so the earliest visit is written last
        for (s, a), G in first_visit.items():
            N[s][a] += 1
            Q[s][a] += (G - Q[s][a]) / N[s][a]
            pi[s] = Q[s].index(max(Q[s]))    # greedy action
        if show:
            waiting.pop(0)
            scenes.append(dict(episode=episode_num, steps=steps, before=before, after=pi[:], delivered=terminated))
        if episode_num in keep:
            policies[episode_num] = pi[:]
    return scenes, policies


def optimal_values():
    V = [0.0] * N_STATES
    for _ in range(100):
        V = [max(r + (0 if done else V[s_next]) for s_next, r, done in MODEL[s]) for s in range(N_STATES)]
    return V


def policy_status(pi, V):
    """For each state: does following the greedy policy never arrive, take a detour, or take an optimal route?"""
    status = [NEVER] * N_STATES
    for start in VALID:
        s, total, done = start, 0, False
        for _ in range(200):
            s, r, done = MODEL[s][pi[s]]
            total += r
            if done:
                status[start] = OPTIMAL if total == V[start] else DETOUR
                break
    return status


# ---------- Look ----------

W, H, SS = 928, 752, 2                      # drawn at twice the size, then scaled down for smooth edges
BG, INK, MUTED = (11, 14, 23), (238, 242, 250), (132, 143, 166)
TILE = [(33, 40, 60), (191, 138, 46), (24, 148, 124)]
STREAK, TAXI, RED, GOLD = (92, 205, 255), (255, 209, 59), (255, 92, 92), (255, 214, 92)
STOP_COLORS = [(235, 98, 88), (120, 190, 95), (240, 196, 70), (98, 145, 240)]
BOARD, TOP, LEFTS = 410, 196, (40, 478)
CELL = BOARD / 5


def font(size, bold=False):
    try:
        return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", int(size * SS), index=1 if bold else 0)
    except OSError:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / name), int(size * SS * 0.88))


FONTS = {}


def text(draw, xy, label, size, color=INK, bold=False, anchor="la"):
    key = size, bold
    if key not in FONTS:
        FONTS[key] = font(size, bold)
    draw.text((xy[0] * SS, xy[1] * SS), label, font=FONTS[key], fill=color, anchor=anchor)


def mix(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def center(board, col, row):
    return LEFTS[board] + (col + 0.5) * CELL, TOP + (row + 0.5) * CELL


def box(draw, x0, y0, x1, y1, radius, **style):
    if "width" in style:
        style["width"] = int(style["width"] * SS)
    draw.rounded_rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], radius * SS, **style)


def arrow(draw, x, y, direction, color, size=15):
    dx, dy = STEP[direction]
    px, py = -dy, dx
    tip, tail, neck = (x + dx * size, y + dy * size), (x - dx * size, y - dy * size), (x + dx * size * 0.2, y + dy * size * 0.2)
    draw.line([tail[0] * SS, tail[1] * SS, (x + dx * size * 0.6) * SS, (y + dy * size * 0.6) * SS], fill=color, width=int(3.4 * SS))
    draw.polygon([(tip[0] * SS, tip[1] * SS), ((neck[0] + px * 8.5) * SS, (neck[1] + py * 8.5) * SS),
                  ((neck[0] - px * 8.5) * SS, (neck[1] - py * 8.5) * SS)], fill=color)


def draw_board(draw, board, view, focus):
    """view = (policy, status, new policy, new status, progress from old to new)."""
    pi0, status0, pi1, status1, t = view
    passenger = IN_TAXI if board else PASSENGER
    dim = 0.45 + 0.55 * focus
    color = mix(BG, INK, 0.35 + 0.65 * focus)
    text(draw, (LEFTS[board], TOP - 34), ("Get the passenger", "Drive to the destination")[board], 18, color, bold=True)
    for row in range(5):
        for col in range(5):
            s = int(env.encode(row, col, passenger, DESTINATION))
            x, y = center(board, col, row)
            half = CELL / 2 - 3
            tile = mix(BG, mix(TILE[status0[s]], TILE[status1[s]], t), dim)
            box(draw, x - half, y - half, x + half, y + half, 10, fill=tile)
            changed = pi0[s] != pi1[s]
            a = pi1[s] if t >= 0.5 else pi0[s]
            strength = (abs(2 * t - 1) if changed else 1.0) * dim
            if changed and 0 < t < 1:
                box(draw, x - half, y - half, x + half, y + half, 10, outline=mix(tile, INK, math.sin(math.pi * t)), width=3)
            if a < 4:
                bright = 0.5 if status1[s] == NEVER else 0.95
                arrow(draw, x, y, a, mix(tile, INK, bright * strength))
            else:
                legal = MODEL[s][a][1] != -10
                label = "pick up" if a == 4 else "drop off"
                text(draw, (x, y), label, 14, mix(tile, INK if legal else RED, strength), bold=True, anchor="mm")
    for row, col in WALLS:
        x = LEFTS[board] + (col + 1) * CELL
        box(draw, x - 3.5, TOP + row * CELL + 1, x + 3.5, TOP + (row + 1) * CELL - 1, 3.5, fill=mix(BG, (214, 222, 240), dim))
    for i, (row, col) in enumerate(env.locs):
        x, y = LEFTS[board] + col * CELL + 16, TOP + row * CELL + 16
        shown = i == (DESTINATION if board else PASSENGER)
        draw.ellipse([(x - 9) * SS, (y - 9) * SS, (x + 9) * SS, (y + 9) * SS], fill=mix(BG, STOP_COLORS[i], dim * (1 if shown else 0.55)))
        text(draw, (x, y + 0.5), "RGYB"[i], 11, BG, bold=True, anchor="mm")


def draw_person(draw, x, y, scale=1.0):
    r = 7 * scale
    for grow, color in ((2.5, BG), (0, INK)):
        draw.ellipse([(x - r - grow) * SS, (y - 2.3 * r - grow) * SS, (x + r + grow) * SS, (y - 0.3 * r + grow) * SS], fill=color)
        box(draw, x - 1.45 * r - grow, y - grow, x + 1.45 * r + grow, y + 2 * r + grow, r, fill=color)


def draw_taxi(image, x, y, direction, on_board):
    """A small car seen from above, facing the way it drives."""
    size = 60 * SS
    car = Image.new("RGBA", (size, size))
    d = ImageDraw.Draw(car)
    r = lambda x0, y0, x1, y1, radius, fill: d.rounded_rectangle([v * SS for v in (x0, y0, x1, y1)], radius * SS, fill=fill)
    r(6, 13, 54, 47, 11, BG + (255,))
    r(8, 15, 52, 45, 9, TAXI + (255,))
    r(34, 19, 42, 41, 3, (40, 48, 70, 255))
    r(14, 19, 19, 41, 2.5, (40, 48, 70, 255))
    if on_board:
        d.ellipse([20.5 * SS, 23.5 * SS, 33.5 * SS, 36.5 * SS], fill=INK + (255,), outline=BG + (255,), width=2 * SS)
    car = car.rotate([-90, 90, 0, 180][direction], resample=Image.BICUBIC)
    image.paste(car, (int(x * SS - size / 2), int(y * SS - size / 2)), car)


# ---------- One episode as a function of time ----------

def episode_clock(steps):
    return min(max(EPISODE_SECONDS / len(steps), STEP_SECONDS[0]), STEP_SECONDS[1])


def taxi_at(steps, time):
    """Taxi position after `time` steps (a fraction is part of the way). Returns (board, x, y, direction, step index)."""
    i = min(int(time), len(steps) - 1)
    t = min(time - i, 1.0)
    s, a, _, _ = steps[i]
    row, col, passenger, _ = DECODED[s]
    direction = next((steps[j][1] for j in range(i, -1, -1) if steps[j][1] < 4), 2)
    x, y = float(col), float(row)
    if a < 4:
        dx, dy = STEP[a]
        reach = 0.2 * math.sin(math.pi * t) if MODEL[s][a][0] == s else t      # bump into the wall, or drive on
        x, y = x + dx * reach, y + dy * reach
    board = 1 if passenger == IN_TAXI or (a == 4 and MODEL[s][a][1] != -10 and t > 0.5) else 0
    return board, x, y, direction, i


def draw_streak(image, steps, time, fade=1.0):
    """A glowing streak: bright at the taxi, fading behind it, with a faint trace of the whole path."""
    masks = [Image.new("L", (W, H), 0) for _ in range(2)]
    draws = [ImageDraw.Draw(m) for m in masks]
    samples = np.arange(0, time + 1e-9, 0.125)
    last = {}
    for u in samples:
        board, col, row, _, _ = taxi_at(steps, u)
        x, y = center(board, col, row)
        level = 0.2 + 0.8 * math.exp(-(time - u) / 3.2)
        if board in last:
            width = 4 + 7 * level
            draws[board].line([last[board], (x, y)], fill=int(255 * level * fade), width=int(width))
            draws[board].ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=int(255 * level * fade))
        last[board] = (x, y)
    core = Image.fromarray(np.maximum(*[np.asarray(m) for m in masks]))
    glow = core.filter(ImageFilter.GaussianBlur(9)).point(lambda v: min(255, int(v * 0.9)))
    for mask, color in ((glow, STREAK), (core.filter(ImageFilter.GaussianBlur(0.8)), mix(STREAK, INK, 0.25))):
        image.paste(Image.new("RGB", image.size, color), (0, 0), mask.resize(image.size, Image.BILINEAR))


def draw_events(draw, steps, time):
    """Short labels that float up where something happens."""
    for i in range(max(0, int(time) - 6), min(int(time) + 1, len(steps))):
        s, a, r, random = steps[i]
        age = (time - i) * episode_clock(steps) / 0.95
        if not 0 <= age < 1:
            continue
        row, col, passenger, _ = DECODED[s]
        x, y = center(1 if passenger == IN_TAXI else 0, col, row)
        strength = 1 - age ** 2
        if r == -10:
            radius = 18 + 24 * age
            draw.ellipse([(x - radius) * SS, (y - radius) * SS, (x + radius) * SS, (y + radius) * SS],
                         outline=RED + (int(230 * strength),), width=4 * SS)
            pill(draw, x, y - 34 - 16 * age, "\u221210", RED, strength)
        elif random:
            pill(draw, x, y - 34 - 16 * age, "random", INK, strength)


def pill(draw, x, y, label, color, strength, size=15):
    width = 9 * len(label) + 16
    box(draw, x - width / 2, y - 12, x + width / 2, y + 12, 12, fill=color + (int(245 * strength),))
    text(draw, (x, y + 0.5), label, size, BG + (int(255 * strength),), bold=True, anchor="mm")


# ---------- Whole frame ----------

TITLES = {"es": "MONTE CARLO  \u00b7  EXPLORING STARTS", "soft": "MONTE CARLO  \u00b7  EPSILON-SOFT POLICY"}


def result_text(scene, V):
    steps = scene["steps"]
    illegal = sum(r == -10 for _, _, r, _ in steps)
    if scene["delivered"]:
        extra = V[START_STATE] - sum(r for _, _, r, _ in steps)
        if extra == 0:
            return f"Delivered in {len(steps)} steps, the best possible route."
        if illegal:
            return f"Delivered in {len(steps)} steps, with {illegal} illegal action{'s' * (illegal > 1)}."
        return f"Delivered, but {int(extra)} step{'s' * (extra > 1)} longer than the best route."
    picked_up = any(DECODED[s][2] == IN_TAXI for s, _, _, _ in steps)
    where = "Picks up the passenger, but never gets to Y." if picked_up else "Never reaches the passenger."
    if illegal:
        return f"{where} {illegal} illegal action{'s, \u221210 each' if illegal > 1 else ' (\u221210)'}."
    return f"{where} Stopped after {MAX_TRAIN_STEPS} steps."


def draw_key(draw):
    """What the cell colors mean: where the arrows lead from there."""
    x = LEFTS[0]
    for k, label, width in ((NEVER, "Never arrives", 142), (DETOUR, "Arrives, with a detour", 200), (OPTIMAL, "Best route", 0)):
        box(draw, x, 622, x + 14, 636, 4, fill=mix(TILE[k], INK, 0.1))
        text(draw, (x + 22, 629), label, 14, MUTED, anchor="lm")
        x += width


def draw_timeline(draw, marks, episode):
    """Where we are in training, on a log scale, with a dot for every episode shown."""
    x0, x1, y = 40, LEFTS[1] + BOARD, 714
    place = lambda e: x0 + (x1 - x0) * math.log10(e + 1) / math.log10(N_EPISODES)
    box(draw, x0, y - 2, x1, y + 2, 2, fill=TILE[NEVER])
    box(draw, x0, y - 2, place(episode), y + 2, 2, fill=STREAK)
    for mark in marks:
        x, r = place(mark), 5
        draw.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=STREAK if mark <= episode else (70, 80, 104),
                     outline=BG, width=2 * SS)
    text(draw, (x0, y + 10), "episode 1", 12, MUTED)
    text(draw, (x1, y + 10), f"{N_EPISODES:,}  (log scale)", 12, MUTED, anchor="ra")


def draw_frame(job):
    method, kind, scene, view, value, caption = job
    image = Image.new("RGB", (W * SS, H * SS), BG)
    draw = ImageDraw.Draw(image, "RGBA")
    steps = scene["steps"]
    time = value if kind == "drive" else len(steps) if kind == "learn" else 0
    board, col, row, direction, i = taxi_at(steps, time)
    done = time >= len(steps)
    focus = (1.0, 1.0) if kind == "forward" or done else (1.0 - board, float(board))

    episode = int(value) if kind == "forward" else scene["episode"]
    text(draw, (40, 44), TITLES[method], 15, MUTED, bold=True)
    text(draw, (40, 68), f"Episode {episode:,}", 46, INK, bold=True)
    if kind == "forward":
        text(draw, (LEFTS[1] + BOARD, 88), "training\u2026", 22, STREAK, bold=True, anchor="ra")
    else:
        reward = int(sum(r for _, _, r, _ in steps[:len(steps) if done else i + (time > i)]))
        text(draw, (LEFTS[1] + BOARD, 44), f"step {min(i + 1, len(steps))} of {MAX_TRAIN_STEPS}", 15, MUTED, anchor="ra")
        text(draw, (LEFTS[1] + BOARD, 74), f"Reward {reward}".replace("-", "\u2212"), 30,
             RED if reward < 0 else (94, 224, 190) if reward > 0 else MUTED, bold=True, anchor="ra")
    for b in (0, 1):
        draw_board(draw, b, view, focus[b])
    draw_key(draw)
    draw_timeline(draw, scene["marks"], episode)

    if kind != "forward":
        draw_streak(image, steps, time)
        draw = ImageDraw.Draw(image, "RGBA")
        picked_up = next((j for j, (s, a, r, _) in enumerate(steps) if a == 4 and r != -10), None)
        px, py = center(0, env.locs[PASSENGER][1], env.locs[PASSENGER][0])
        if picked_up is None or time < picked_up + 0.5:
            draw_person(draw, px + 25, py - 19, 0.8)
        x, y = center(board, col, row)
        if picked_up is not None and time >= picked_up:       # ring where the passenger gets in
            age = (time - picked_up) * episode_clock(steps) / 0.8
            if age < 1:
                for b in (0, 1):
                    qx, qy = center(b, env.locs[PASSENGER][1], env.locs[PASSENGER][0])
                    radius = 24 + 30 * age
                    draw.ellipse([(qx - radius) * SS, (qy - radius) * SS, (qx + radius) * SS, (qy + radius) * SS],
                                 outline=INK + (int(255 * (1 - age)),), width=5 * SS)
        if done and scene["delivered"]:
            for k in (0, 1):
                radius = 40 + 11 * k
                draw.ellipse([(x - radius) * SS, (y - radius) * SS, (x + radius) * SS, (y + radius) * SS],
                             outline=GOLD + (230 - 130 * k,), width=(5 - 2 * k) * SS)
        draw_taxi(image, x, y, direction, board == 1 and not (done and scene["delivered"]))
        draw = ImageDraw.Draw(image, "RGBA")
        draw_events(draw, steps, time)
        if done and scene["delivered"]:
            pill(draw, x, y - 44, "+20", GOLD, 1.0, size=17)
    if caption:
        text(draw, (40, 660), caption, 22, INK)
    return image.resize((W, H), Image.LANCZOS).tobytes()


def make_jobs(method, scenes, policies):
    V = optimal_values()
    jobs = []
    for scene in scenes:
        scene["marks"] = [s["episode"] for s in scenes]
    for n, scene in enumerate(scenes):
        steps, clock = scene["steps"], episode_clock(scene["steps"])
        before, after = policy_status(scene["before"], V), policy_status(scene["after"], V)
        old, new = (scene["before"], before), (scene["after"], after)
        still, result = (*old, *old, 0.0), result_text(scene, V)
        jobs += [(method, "drive", scene, still, 0.0, "")] * round(INTRO * FPS)
        jobs += [(method, "drive", scene, still, f / FPS / clock, "") for f in range(1, int(len(steps) * clock * FPS) + 1)]
        jobs += [(method, "learn", scene, still, 0, result)] * round(RESULT * FPS)
        n_changed = sum(a != b for a, b in zip(scene["before"], scene["after"]))
        learned = result + f"  It changes {n_changed or 'no'} arrow{'s' * (n_changed != 1)}."
        frames = round(LEARN * FPS)
        jobs += [(method, "learn", scene, (*old, *new, ease((f + 1) / frames)), 0, learned) for f in range(frames)]
        jobs += [(method, "learn", scene, (*new, *new, 0.0), 0, learned)] * round((HOLD if n + 1 < len(scenes) else 3 * HOLD) * FPS)
        if n + 1 < len(scenes):              # fast-forward to the next episode shown
            first, last = scene["episode"], scenes[n + 1]["episode"]
            between = [e for e in sorted(policies) if first < e < last]
            picks = [between[k] for k in np.unique(np.linspace(0, len(between) - 1, FORWARD_SNAPSHOTS).astype(int))] if between else []
            path = [new] + [(policies[e], policy_status(policies[e], V)) for e in picks]
            path.append((scenes[n + 1]["before"], policy_status(scenes[n + 1]["before"], V)))
            episodes = [first] + picks + [last]
            frames = round(FORWARD * FPS)
            for f in range(frames):
                position = (f + 1) / frames * (len(path) - 1)
                k = min(int(position), len(path) - 2)
                t = position - k
                jobs.append((method, "forward", scene, (*path[k], *path[k + 1], t), episodes[k] + (episodes[k + 1] - episodes[k]) * t, ""))
    return jobs


def save_video(frames, path):
    mp4, gif = path.with_suffix(".mp4"), path.with_suffix(".gif")
    encoder = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(mp4)],
                               stdin=subprocess.PIPE)
    for frame in frames:
        encoder.stdin.write(frame)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];"
                    "[b][p]paletteuse=dither=none:diff_mode=rectangle", str(gif)], check=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=10) as pool:
        methods = {"es": "on_policy_es", "soft": "on_policy_soft"}
        results = dict(zip(methods, pool.map(train, methods)))
        for method, folder in methods.items():
            jobs = make_jobs(method, *results[method])
            runs = [(same[0], len(same)) for same in (list(group) for _, group in groupby(jobs, key=id))]   # held frames are drawn once
            images = pool.map(draw_frame, [job for job, _ in runs], chunksize=8)
            save_video((image for image, (_, count) in zip(images, runs) for _ in range(count)), HERE / folder / "learning_animation")
            print(f"saved {folder}/learning_animation.gif and .mp4: {len(jobs) / FPS:.0f} seconds")

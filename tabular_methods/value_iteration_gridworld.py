N = 4
STATES = range(N * N)
ACTIONS = range(4)                           # 0 up, 1 down, 2 left, 3 right
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
GOAL = N * N - 1                             # bottom right, the only terminal state
GAMMA = 1.0
THETA = 1e-8
import numpy as np
import copy

# ---------- Environment dynamics ----------

def step(s, a):
    """Known model: returns (next state, reward)."""
    if s == GOAL:
        return s, 0.0
    row, col = divmod(s, N)
    dr, dc = MOVES[a]
    row = min(max(row + dr, 0), N - 1)
    col = min(max(col + dc, 0), N - 1)
    return row * N + col, -1.0



# ---------- Value iteration ----------

def value_iteration():
    V = np.zeros(N * N)
    while True:
        delta = 0
        for s in STATES:
            if s == GOAL:
                continue
            v = V[s]
            # bellman optimality backup
            V[s] = max([step(s, a)[1] + GAMMA * V[step(s, a)[0]] for a in ACTIONS])
            delta = max(delta, abs(v - V[s]))
        if delta < THETA:
            break
    return V

def show_policy(pi, N=4):
    cells = ["".join(arrow for arrow, p in zip("↑↓←→", row) if p > 0) for row in pi]
    cells[-1] = "G"                          # goal is the last state
    for i in range(0, N * N, N):
        print(" ".join(f"{c:^4}" for c in cells[i:i + N]))


if __name__ == "__main__":
    optimal_values = value_iteration()
    print("Optimal state values: ")
    print(optimal_values.reshape(N, N))
    # compute and display the optimal policy based on the optimal state values to visualize optimal policy. arrows like in policy_iteration_gridworld.py, 
    optimal_policy = np.zeros((N * N, 4))
    for s in STATES:
        if s == GOAL:
            continue
        q_values = [step(s, a)[1] + GAMMA * optimal_values[step(s, a)[0]] for a in ACTIONS]
        best = np.isclose(q_values, np.max(q_values))  
        best = best.astype(int)
        optimal_policy[s] = best / np.sum(best)
    print("Optimal policy: ")
    show_policy(optimal_policy, N)
    
N = 4
STATES = range(N * N)
ACTIONS = range(4)                           # 0 up, 1 down, 2 left, 3 right
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]
GOAL = N * N - 1                             # bottom right, the only terminal state
GAMMA = 1.0
THETA = 1e-8
import numpy as np
import copy

def step(s, a):
    """Known model: returns (next state, reward)."""
    if s == GOAL:
        return s, 0.0
    row, col = divmod(s, N)
    dr, dc = MOVES[a]
    row = min(max(row + dr, 0), N - 1)
    col = min(max(col + dc, 0), N - 1)
    return row * N + col, -1.0




# ---------- Policy iteration ----------

def policy_evaluation(pi):
    V = np.zeros(N * N)
    n_states = V.shape[0]
    iteration = 0
    max_difference = float('inf')
    while max_difference>THETA:
        iteration += 1
        max_difference = float('-inf')
        for state in range(n_states-1):  # exclude the terminal state (bottom-right corner)
            old_value = copy.deepcopy(V[state])
            v_new = 0
            for a in [0,1,2,3]:
                prob = pi[state][a]
                s_new, r = step(state, a)
                # bellaman equation backup  v(s) = sigma_a [   
                #                                           pi(a|s) [ 
                #                                                   sigma_s' [ 
                #                                                           p(s'|s,a) * (r + v(s')) 
                #                                                             ]  
                #                                                    ] 
                #                                           ]
                v_new += prob*(r + GAMMA*V[s_new])
            V[state] = v_new
            max_difference = max(max_difference , abs(v_new - old_value))
    # print(f"Iteration {iteration}, State {state}, max_difference {max_difference}")
    # print(V.reshape(N, N).round(2))
    return V

def policy_improvement(V):
    pi = np.zeros((N * N, 4)) 
    
    for state in range(N*N):
        q_values = []
        for a in [0,1,2,3]:
            s_new, r = step(state,a)

            q_sa = r + GAMMA*V[s_new]
            q_values.append(q_sa)
        best = np.isclose(q_values, np.max(q_values))  
        best = best.astype(int)
        pi[state] = best / best.sum()                    # [0, 0.5, 0, 0.5]

    return pi


def show_policy(pi, N=4):
    cells = ["".join(arrow for arrow, p in zip("↑↓←→", row) if p > 0) for row in pi]
    cells[-1] = "G"                          # goal is the last state
    for i in range(0, N * N, N):
        print(" ".join(f"{c:^4}" for c in cells[i:i + N]))

def policy_iteration():
    
    pi = np.full((N * N, 4), 0.25)           # random policy
    
    while(True):
        V_pi = policy_evaluation(pi)
        
        pi_new = policy_improvement(V_pi)

        if np.max(abs(pi_new-pi)) < THETA:
            pi = pi_new
            break
        pi = pi_new
    return pi, V_pi
if __name__ == "__main__":
    pi_opt, V_opt = policy_iteration()
    print("Optimal Policy:")
    show_policy(pi_opt)
    print("Optimal Value Function:")
    print(V_opt.reshape(N, N))
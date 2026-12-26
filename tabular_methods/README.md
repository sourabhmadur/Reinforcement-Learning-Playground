## Contents

This folder has implementations for policy iteration and value iterations for a simple grid world, starting from the top left and with the terminal state being the bottom-right state.

The transition dynamics in this environment are deterministic, as taking an action from a state would always deterministically end up at another state with probability 1 in the grid. This makes the Bellman equation simpler for estimating V.

Both policy iteration and value iteration converge to the following optimal state values and optimal policy:

Optimal state values:

```text
[-6. -5. -4. -3.]
[-5. -4. -3. -2.]
[-4. -3. -2. -1.]
[-3. -2. -1.  0.]
```

Optimal policy:

```text
↓→   ↓→   ↓→   ↓
↓→   ↓→   ↓→   ↓
↓→   ↓→   ↓→   ↓
→    →    →    G
```

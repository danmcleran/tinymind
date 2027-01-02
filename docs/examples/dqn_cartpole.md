---
title: DQN Cart-Pole
parent: Examples
nav_order: 79
layout: default
---

# DQN Cart-Pole

Learns to keep a pole upright on a moving cart, in Q16.16 fixed point, from four measured values: the cart's position and speed, and the pole's angle and angular speed. Those cannot be numbered like the rooms of a maze, so neither a Q-table nor `QLearner` fits. `DeepQLearner` (`cpp/deepqlearn.hpp`) learns from the measurements themselves.

## How it works

- **The problem** is the cart-pole of Barto, Sutton and Anderson (1983): every 20 ms the controller pushes the cart to the left or to the right with 10 N. An episode ends when the pole leans by more than 12 degrees or the cart leaves its track, and is cut short after 500 steps (10 seconds). The cart and pole are simulated in `double`; everything the learner and the controller compute is fixed point.
- **The reward** is -1 for the step in which the pole falls and 0 otherwise. A Q value is then minus the discounted nearness of the next fall and stays in [-1, 0], far from the ends of the format.
- **Terminal transitions.** `remember()` takes a flag that says whether the episode ended. A fall sets it, so nothing is added for what would follow. Reaching the limit of 500 steps does not, because the pole is still up.
- **Replay memory.** The last 5,000 transitions are kept and each step trains on one of them, drawn at random.
- **The network** has 4 inputs, 24 hidden ReLU neurons and 2 linear outputs, and learns with plain SGD at a rate of 0.02 and a discount factor of 0.99. The target network is refreshed every 500 steps.
- **Keeping the best weights.** Q-learning with a network does not settle: a controller that balances may be worse some thousand steps later. Every 2,000 steps the current weights play 20 episodes, and the best weights so far are kept. The final test uses other episodes.

## Memory

| Object | Bytes |
|---|---|
| Network, with what training needs | 3,012 |
| Target network, and the controller that is deployed | 824 |
| `DeepQLearner` with 5,000 transitions of replay memory | 203,872 |

Almost all of it is replay memory, at 40 bytes per transition. With 1,000 transitions the learner takes 43,872 bytes. Over the 20 seeds below, 13 controllers then balance every test episode, but one balances none, and the mean length falls to 468 steps.

## Build and run

```bash
cd examples/dqn_cartpole
make release
make run                          # 100,000 training steps, under a second
cd output && ./dqn_cartpole 2     # another seed
make plot                         # needs matplotlib; a venv/pyenv works if it is not already in your Python
```

`make run` writes `output/dqn_cartpole_training.csv` (the mean length of 20 test episodes, every 2,000 steps) and `output/dqn_cartpole_test.csv` (one episode of the best controller, step by step).

## Output

![DQN cart-pole]({{ site.baseurl }}/assets/plots/dqn_cartpole.png)

With the default seed the best controller keeps the pole up for all 500 steps in 98 of 100 test episodes; the shortest lasts 459. Training depends on the seed, as it usually does with deep Q-learning: over seeds 1 to 20, 11 controllers balance every test episode and the mean length is 480 of 500 steps, but the two worst balance only 12 and 47 of the 100 episodes (means of 363 and 382 steps).

[Source on GitHub](https://github.com/danmcleran/tinymind/tree/master/examples/dqn_cartpole)

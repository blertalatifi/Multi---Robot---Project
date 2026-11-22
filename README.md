# Multi-Robot AI Coordination in Dynamic Environments

## Project Overview
This project focuses on coordinating autonomous robots in a dynamic warehouse environment using Artificial Intelligence, path planning, and task allocation.

The goal is to complete pickup and delivery tasks efficiently while avoiding collisions and adapting to moving obstacles.

## Technologies & Algorithms
- **Python, Jupyter Notebook, Kaggle**
- **PyTorch, NumPy, Pandas, Matplotlib**
- **A*** – Path planning and dynamic replanning
- **MADQN** – Multi-Agent Deep Q-Learning
- **Auction-Based Allocation** – Task assignment based on priorities and robot availability

## Main Features
- Multi-robot warehouse simulation (10×10 grid)
- Autonomous pickup and delivery tasks
- Collision avoidance and coordinated movement
- Dynamic and moving obstacle handling
- MADQN training and A* recovery
- Performance evaluation and scalability testing

## Experimental Results

| Test | Result |
|---|---|
| A* baseline | 3/3 deliveries, 17 steps |
| MADQN training | 100 episodes |
| MADQN evaluation | 2/3 deliveries per test; 0/20 full successes |
| Hybrid A* recovery | 3/3 deliveries, 10 recovery steps |
| Moving obstacle simulation | 12 steps, 0 collisions |
| Multi-robot A* coordination | 3/3 goals, 15 steps, 0 collisions |
| Scalability | A* planning tested with 1–3 robots |

## Limitations & Future Work
The MADQN model requires further training and optimization to achieve reliable completion of all tasks. Future improvements include PPO, larger robot teams, and more extensive dynamic-environment testing.

The hybrid recovery is a demonstration rather than an independently evaluated policy.

## Project File
**`MultiRobot_Project.ipynb`** – Implementation, simulations, and experimental results.

## Conclusion
The project demonstrates effective A*-based multi-robot coordination, task allocation, and obstacle avoidance, while highlighting opportunities to improve reinforcement learning performance.

# Multi-Robot AI Coordination in Dynamic Environments

## Project Overview

An AI-powered multi-robot system designed to coordinate
autonomous robots in a dynamic 10×10 warehouse environment.

The objective is to complete pickup and delivery tasks
efficiently while avoiding collisions and adapting to
moving obstacles.

Originally developed in Jupyter Notebook and Kaggle,
the project now includes an interactive Streamlit dashboard.

## Technologies & Algorithms

- Python, PyTorch, NumPy, Pandas
- Matplotlib, Plotly, Streamlit
- A* and Coordinated Space-Time A*
- Multi-Agent Deep Q-Network (MADQN)
- Hybrid MADQN + A* Recovery
- Auction-Based Task Allocation

## Main Features

- Interactive multi-robot simulation
- Autonomous pickup and delivery
- Collision avoidance and robot coordination
- Dynamic obstacles and automatic path replanning
- Priority-based task allocation
- Emergency task assignment
- Algorithm performance comparison and CSV export
- Research results and interactive animation archive

## Experimental Results

| Metric | A* | MADQN | Hybrid |
|---|---:|---:|---:|
| Deliveries | 3/3 | 2/3 | 3/3 |
| Success rate | 100% | 66.67% | 100% |
| Simulation steps | 17 | 110 | 110 |
| Robot movements | 43 | 141 | 141 |
| Observed conflicts | 0 | 0 | 0 |

All three algorithms were evaluated under the same
initial conditions and a common 110-step budget.

The hybrid approach improved MADQN delivery success
from 66.67% to 100% in the tested scenario.

## Installation & Execution

Clone the repository:

```bash
git clone https://github.com/blertalatifi/Multi---Robot---Project.git
cd Multi---Robot---Project
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run app_v7.py --server.port 8508
```

Open: http://localhost:8508

## Testing

```bash
python test_v7.py
```

All 11 automated regression tests passed locally.

## Main Project Files

- `app_v7.py` – Complete interactive dashboard
- `MultiRobot_Project_Cell196.ipynb` – Research and experiments
- `madqn_final_model.pth` – Trained MADQN model
- `benchmark_v6.py` – Algorithm performance evaluation
- `README_V7.md` – Detailed technical documentation

## Limitations & Future Work

The MADQN model requires further optimization.
Hybrid recovery is scenario-specific, and the benchmark
covers one deterministic environment.

Future work includes PPO, larger robot teams,
generalized recovery strategies, and extended testing.

## Conclusion

The project demonstrates the integration of classical
path planning, reinforcement learning, and intelligent
task allocation for autonomous multi-robot coordination.
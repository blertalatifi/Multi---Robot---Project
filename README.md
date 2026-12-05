# AI-Powered Multi-Robot Coordination in Dynamic Environments

## Project Overview

An intelligent multi-robot warehouse system combining
reinforcement learning, dynamic path planning, and
priority-based task allocation.

Robots cooperate to complete pickup and delivery tasks,
avoid collisions, and adapt to changing conditions.

## Installation & Execution

Requirements: Python and Git.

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
python -m streamlit run app_v7.py
```

Open http://localhost:8501 or use the URL displayed in the terminal.

## Technologies & Algorithms

- Python, PyTorch, NumPy, Pandas
- Jupyter Notebook, Matplotlib, Plotly, Streamlit
- A* and Coordinated Space-Time A*
- MADQN and Double DQN fine-tuning
- Hybrid MADQN + A* Recovery
- Auction-Based Task Allocation

## Main Features

- Interactive multi-robot simulation
- Dynamic and moving obstacles
- Emergency task generation and allocation
- Real-time path replanning
- Scalability testing with 3, 5, and 10 robots
- MADQN model optimization
- Advanced performance metrics and CSV export
- Research results and animation archive

## Experimental Results

| Algorithm | Deliveries | Steps | Observed Conflicts |
|---|---:|---:|---:|
| Coordinated A* | 3/3 | 17 | 0 |
| Original MADQN | 2/3 | 110 | 0 |
| Hybrid MADQN + A* | 3/3 | 110 | 0 |
| Fine-tuned MADQN | 3/3 | 17 | 0 |

Additional results:

- Dynamic tasks: 4/4 deliveries in 27 steps.
- Scalability: 27/27 successful simulations.
- Warehouse sizes: 10×10, 15×15, and 20×20.
- MADQN fine-tuning: 300 additional training episodes.
- Automated testing: 31/31 tests passed locally.

## Automated Testing

```bash
python -m unittest discover -v
```

## Main Project Files

- `app_v7.py` – Interactive dashboard
- `MultiRobot_Project_Cell196.ipynb` – Original research
- `madqn_final_model.pth` – Original trained model
- `madqn_optimized_model.pth` – Fine-tuned model
- `dynamic_tasks.py` – Dynamic task allocation
- `scalability.py` – Scalability experiments
- `advanced_metrics.py` – Performance analysis

## Limitations & Future Work

The fine-tuned MADQN achieves full delivery completion
on the original training layout, but generalization to
unseen scenarios remains limited.

Scalability experiments evaluate A* and auction-based
coordination, not MADQN scalability.

Future work includes broader training scenarios,
generalized recovery strategies, and physical robot testing.
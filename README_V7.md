# MultiRobot Intelligence — Warehouse Research Studio

An interactive Streamlit research demonstrator for autonomous warehouse robots, originally developed in `MultiRobot_Project_Cell196.ipynb`. V7 consolidates the dashboard into one entry point while preserving the original notebook, trained model and all previous application versions.

## Quick start (Windows / PowerShell)

Open the project folder in VS Code. Use the Python environment in which the earlier dashboard ran successfully (Streamlit 1.68.0 was used for the earlier browser tests). If dependencies are missing, install them first:

```powershell
python -m pip install -r requirements.txt
```

Run the final dashboard:

```powershell
python -m streamlit run app_v7.py --server.port 8508
```

Open http://localhost:8508 if the browser does not open automatically. Stop the server with Ctrl+C. Live Server is not required.

## Required files

```text
MultiRobot_Final/
  app_v7.py                         # Final dashboard entry point
  simulation.py                     # Recovered environment, A*, saved MADQN
  simulation_v3.py                  # Hybrid recovery
  simulation_v4.py                  # Task auction
  simulation_v5.py                  # Moving obstacles
  benchmark_v6.py                   # Matched performance comparison
  test_v7.py                        # Regression tests
  requirements.txt                  # Dependencies
  .streamlit/config.toml            # Theme
  MultiRobot_Project_Cell196.ipynb   # Original research notebook
  madqn_final_model.pth              # Original model checkpoint
```

Earlier `app*.py` files are not needed by the V7 entry point, but can be retained as version history. Do not overwrite or delete the original research assets. No training is performed by the dashboard.

## Research modules

| Module | Purpose |
|---|---|
| Overview | Navigation and local asset availability |
| Live simulation | A* navigation demo, MADQN inference, Robot 2-specific hybrid recovery |
| Task auction | Standard priority auction, urgent task, safe A* emergency route preview |
| Moving obstacles | Coordinated pickup and delivery, single-robot replanning |
| Performance comparison | Fresh matched runs, measured results, charts and CSV export |
| Saved notebook results | Stored plots, logs and opt-in HTML animations |
| Project notes | Notebook references and research limitations |

## Reproducible benchmark

The main three runs use the same 10 × 10 static map, three robots, initial positions, pickup/delivery tasks and a 110-step ceiling. These results are expected for the supplied checkpoint and fixed scenario, not hard-coded dashboard values:

| Algorithm | Deliveries | Steps | Robot moves | Observed conflicts | Reward |
|---|---:|---:|---:|---:|---:|
| Coordinated space-time A* | 3/3 | 17 | 43 | 0 | 379 |
| MADQN | 2/3 | 110 | 141 | 0 | -370 |
| Hybrid MADQN + A* | 3/3 | 110 | 141 | 0 | -262 |
| MADQN 100-step reference | 2/3 | 100 | 131 | 0 | -300 |

The original MADQN 100-step run is a separate reference. The hybrid uses 100 MADQN steps followed by 10 recovery steps and a restored environment. Coordinated A* in the benchmark is distinct from the A* navigation-only visual demo.

## Regression tests

```powershell
python test_v7.py
```

The 11 checks cover navigation, added obstacle handling, MADQN, hybrid recovery, three auction cases, two moving-obstacle experiments, benchmark and CSV data, and notebook archive availability. The tests also compare hashes of the notebook and model before and after the run. Expected result: `Ran 11 tests ... OK` with the supplied assets. These are fixed-scenario logic and data checks, not browser interaction tests.

### Browser acceptance checklist

- Open the Overview page and all six research modules.
- Test Start, Pause, Next step, Reset and playback speed in live simulation.
- Run MADQN and hybrid recovery and inspect the outcomes.
- Test the three auction experiments and route preview slider.
- Run both moving-obstacle experiments.
- Run the benchmark and download the CSV; confirm four rows of results plus headers.
- Browse saved images and play an original HTML animation only if the notebook is trusted.

## Research limitations

- Fixed deterministic scenarios are not a statistical evaluation or proof of physical safety.
- Observed conflicts count actual same-cell/swap outcomes, not blocked attempts.
- The hybrid recovery is specific to Robot 2, not general recovery for every robot.
- Auction assignment and route preview do not demonstrate executed deliveries.
- Jupyter widgets need their original kernel. Saved HTML is opt-in; it can contain executable scripts.
- A separately trained DQN checkpoint has not been verified and DQN is not separately benchmarked.
- Simulation steps are not wall-clock execution time.

V7 changes the presentation and navigation, not the algorithms. The regression tests passed in the preparation environment; the V7 browser interface still requires the acceptance checks above.

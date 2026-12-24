# Column Generation Cutting Stock Optimizer

A from-scratch **Column Generation** solver built with **Python**, **NumPy**, **SciPy (HiGHS LP/MILP)**, **Pandas**, **Matplotlib**, and **Streamlit** to solve the 1D **Cutting Stock Problem**, iteratively generating negative-reduced-cost cutting patterns via a **Knapsack pricing subproblem** and benchmarking material utilization against **First-Fit Decreasing (FFD)**.

🚀 **Live Demo:** [Try the Column Generation Cutting Stock Lab Here](https://oscar-cutting-stock-cg.streamlit.app/)

## Modular Column Generation Architecture
```mermaid
flowchart LR
    A["Trivial Initial Patterns<br/>Single-Item Cut Columns"] --> B["Restricted Master Problem (RMP)<br/>HiGHS LP Relaxation (linprog)"]
    B --> C["Dual Prices π_i<br/>Shadow Values per Cut Length"]
    C --> D["Pricing Subproblem<br/>Bounded Knapsack (scipy.optimize.milp)"]
    D --> E["Reduced Cost < 0?<br/>Add Pattern or Solve Final IP vs. FFD"]
```

## Project Structure
* `src/cutting_stock_cg.py` — Implements the full **Column Generation** loop: initializes trivial single-item patterns, solves the **RMP** via `scipy.optimize.linprog` (`highs`), extracts dual variables $\pi_i$, solves the **Knapsack pricing subproblem** with `scipy.optimize.milp`, and computes the final integer cutting plan.
* `src/cutting_benchmarks.py` — Generates industrial roll-width and demand instances and implements the **First-Fit Decreasing (FFD)** heuristic baseline for side-by-side comparison.
* `app.py` — Interactive Streamlit workstation with controls for master roll width, cut length types, and random seed, visualizing LP bound convergence, used length vs. trim loss per active pattern, and the full cutting plan table.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Dual-Driven Pattern Discovery:** Avoids enumerating exponentially many cutting patterns by querying exact dual shadow prices from the HiGHS LP relaxation.
* **Exact Pricing & Final Integer Plan:** Uses `scipy.optimize.milp` to solve both the bounded knapsack pricing subproblem and the final restricted integer program over generated columns.
* **Industrial Waste Benchmarking:** Quantifies master rolls saved and material utilization gain directly against a **First-Fit Decreasing (FFD)** heuristic.
<img width="930" height="391" alt="image" src="https://github.com/user-attachments/assets/fca5c043-2b40-40fd-af34-04aa32aed0a6" />

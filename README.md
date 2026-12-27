# Configurable Cache Simulator

A Python CLI CPU cache simulator for generating memory-access traces from real workloads, running configurable cache simulations, and reproducing experimental results.

## Setup

Requires Python **3.11+**.

```powershell
cd "CA Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How to Run the Project

```powershell
python main.py
```

Or using the virtual environment directly:

```powershell
.\.venv\Scripts\python.exe main.py
```

## How to Reproduce Experiments

```powershell
python run_experiments.py
```

This runs all workloads across two input sizes (matrix: `32x32`, `64x64`; other workloads: `5000`, `10000`) using a base configuration of **4 KB, 32 B blocks, 4-way set associative, LRU** (varying one parameter per sweep), and writes:

- `results/csv/all_results.csv` and per-experiment CSVs (`capacity.csv`, `block_size.csv`, `associativity.csv`, `policy.csv`)
- `results/graphs/*.png`
- `results/trace_samples/` (first 500 accesses of each trace)

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

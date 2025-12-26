# Selective VRP Solver

A solver for the Selective Vehicle Routing Problem with family constraints using Variable Neighborhood Descent (VND) and local search heuristics.

## Features

- Multi-start heuristic with proximity-based selection
- Best-Fit Decreasing packing algorithm
- Nearest Neighbor routing
- Variable Neighborhood Descent (VND) with:
  - 2-opt moves
  - Swap moves
  - Relocation moves
- Same-family replacement operator
- Feasibility checking

## Usage

```bash
python main.py
```

The solver expects `instance.txt` in the parent directory and writes `solution.txt` to the parent directory.

## Input Format

The instance file should contain:
1. First line: `num_nodes num_families num_required capacity vehicles`
2. Second line: family member counts
3. Third line: required visits per family
4. Fourth line: demand per family
5. Remaining lines: cost matrix (distances between nodes)

## Output Format

The solution file contains:
- First line: `Cost: <total_cost>`
- Following lines: routes (one per line), where each route is a sequence of node IDs separated by dashes, or `0` for empty routes

## Requirements

Python 3.x (uses only standard library)


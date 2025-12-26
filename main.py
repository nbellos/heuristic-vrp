"""Main entry point for Selective VRP solver"""
import sys
import os

from Model import create_model, write_solution, load_solution
from Solver import Solver
from checker import check_feasibility


def main():
    import time
    # Use absolute paths relative to project root for portability
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    instance_path = os.path.join(ROOT, 'instance.txt')
    output_path = os.path.join(ROOT, 'solution.txt')
    
    print("Loading model...")
    model = create_model(instance_path)
    if model.num_nodes == 0:
        print("ERROR: Failed to load model")
        return 1
    
    print(f"Model loaded: {model.num_nodes} nodes, {model.num_fam} families, {model.vehicles} vehicles")
    print(f"Total required visits: {model.num_req}")
    print(f"Vehicle capacity: {model.capacity}")
    
    start_time = time.time()
    best_solution = None
    best_cost = float('inf')
    
    # Multi-start with seeds 1-5
    for seed in range(1, 6):
        print(f"\n{'='*60}")
        print(f"Run {seed}/5 (seed={seed})")
        print(f"{'='*60}")
        
        solver = Solver(model, seed=seed)
        sol = solver.solve_baseline()
        
        print(f"Baseline: cost = {sol.cost}")
        
        # Check feasibility
        if not check_feasibility(model, sol):
            print("ERROR: Baseline solution is not feasible!")
            continue
        
        # Run VND (time limit per run)
        time_remaining = 240.0 - (time.time() - start_time)
        if time_remaining > 10:  # At least 10 seconds per run
            sol = solver.solve_vnd(time_limit=min(time_remaining * 0.7, 40.0))
            print(f"After VND: cost = {sol.cost}")
        
        # Same-family replacement
        time_remaining = 240.0 - (time.time() - start_time)
        if time_remaining > 5:
            solver.same_family_replacement()
            sol = solver.sol
            print(f"After same-family replacement: cost = {sol.cost}")
        
        # Check feasibility
        if not check_feasibility(model, sol):
            print("ERROR: Solution is not feasible!")
            continue
        
        # Update best
        if sol.cost < best_cost:
            best_cost = sol.cost
            best_solution = solver._clone_solution(sol)
            print(f"✓ New best solution: {best_cost}")
        
        # Check total time limit
        if time.time() - start_time > 240.0:
            print("Time limit reached")
            break
    
    if best_solution is None:
        print("ERROR: No feasible solution found!")
        return 1
    
    print(f"\n{'='*60}")
    print(f"Best solution cost: {best_cost}")
    print(f"{'='*60}")
    
    # Final feasibility check
    if not check_feasibility(model, best_solution):
        print("ERROR: Best solution is not feasible!")
        return 1
    
    # Force cost consistency before writing
    best_solution.cost = sum(rt.cost for rt in best_solution.routes)
    
    print(f"\nWriting solution to {output_path}...")
    write_solution(model, best_solution, output_path)
    print("✓ Solution written")
    
    # Final safety check: reload and verify round-trip feasibility
    print("\nPerforming final round-trip validation...")
    reloaded_sol = load_solution(model, output_path)
    if check_feasibility(model, reloaded_sol):
        print("✓ Round-trip validation passed")
    else:
        print("ERROR: Round-trip validation failed!")
        return 1
    
    print(f"\nFinal cost: {int(best_solution.cost)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())


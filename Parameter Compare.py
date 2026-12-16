"""SQQPK3043 GA3 - Complete Parameter Comparison (A-U).
Replaces both Parameter Compare.py and Parameter_Compare_A_U.py.
Run beside the original main.py and assign300.txt.
"""

import csv
import time
from pathlib import Path

from main import (
    data, least_cost_solution, total_cost, is_valid_assignment,
    simulated_annealing, RANDOM_SEED, NT
)


# 1. PARAMETER SETTINGS
# A is the baseline; A-G are the original experiments.
# H-L extend the search; M-U test a wider parameter range.
SETTINGS = [
    ("A", 10,   0.995,    5000),
    ("B", 10,   0.995,   10000),
    ("C", 10,   0.995,   50000),
    ("D", 5,    0.995,    5000),
    ("E", 20,   0.995,    5000),
    ("F", 10,   0.990,    5000),
    ("G", 10,   0.999,    5000),
    ("H", 10,   0.995,  100000),
    ("I", 10,   0.995,  500000),
    ("J", 10,   0.999,  100000),
    ("K", 10,   0.9999, 100000),
    ("L", 10,   0.9999, 500000),
    ("M", 10,   0.995,     100),
    ("N", 10,   0.995,     500),
    ("O", 10,   0.995,    1000),
    ("P", 10,   0.500,    5000),
    ("Q", 10,   0.800,    5000),
    ("R", 10,   0.900,    5000),
    ("S", 0.1,  0.995,    5000),
    ("T", 100,  0.995,    5000),
    ("U", 1000, 0.995,    5000),
]
OPTIMAL_COST = 626  # Known optimal cost for the original assign300 dataset.
BASE_FOLDER = Path(__file__).resolve().parent

def save_csv(path, rows):
    """Save a comparison table without requiring external libraries."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_comparison():
    # 2. COMMON INITIAL SOLUTION
    if len(data) != 300 or any(len(row) != 300 for row in data):
        raise ValueError("This comparison is designed for assign300 (300 x 300).")
    initial = least_cost_solution(data)
    initial_cost = total_cost(data, initial)
    assert is_valid_assignment(data, initial)

    print("\n=== SA Parameter Comparison A-U ===")
    print("Dataset: assign300 (300 x 300)")
    print("Initial solution method: Least Cost Method")
    print("Initial LCM cost:", initial_cost)
    print("Random seed:", RANDOM_SEED)
    print("Nt:", NT)
    print("Known optimal cost:", OPTIMAL_COST)

    # 3. RUN ALL 21 SETTINGS USING THE UNCHANGED MAIN ALGORITHM
    results = []
    header = (
        f"{'Setting':<9}{'T':>10}{'Cooling':>10}{'Iterations':>12}"
        f"{'Best cost':>12}{'Improve %':>12}{'Gap %':>10}{'Time (s)':>12}"
    )
    print("\n" + header)
    print("-" * len(header))

    for setting, temperature, cooling_rate, iterations in SETTINGS:
        start = time.perf_counter()
        assignment, best_cost = simulated_annealing(
            data, initial.copy(), temperature=temperature,
            cooling_rate=cooling_rate, iterations=iterations,
            seed=RANDOM_SEED, nt=NT
        )
        runtime = time.perf_counter() - start

        feasible = is_valid_assignment(data, assignment)
        assert feasible, f"Setting {setting}: infeasible assignment"
        assert total_cost(data, assignment) == best_cost
        assert best_cost <= initial_cost

        improvement = initial_cost - best_cost
        improvement_pct = improvement / initial_cost * 100 if initial_cost else 0
        optimality_gap = (best_cost - OPTIMAL_COST) / OPTIMAL_COST * 100

        results.append({
            "Setting": setting,
            "Initial Temperature": temperature,
            "Cooling Rate": cooling_rate,
            "Max Iterations": iterations,
            "Initial Cost": initial_cost,
            "Best Cost": best_cost,
            "Improvement": improvement,
            "Improvement (%)": round(improvement_pct, 2),
            "Optimality Gap (%)": round(optimality_gap, 2),
            "Runtime (s)": round(runtime, 6),
            "Feasible": feasible,
        })

        print(
            f"{setting:<9}{temperature:>10g}{cooling_rate:>10.4f}"
            f"{iterations:>12,}{best_cost:>12}"
            f"{improvement_pct:>11.2f}%{optimality_gap:>9.2f}%"
            f"{runtime:>12.4f}"
        )

    # 4. IDENTIFY THE BEST TESTED SETTING
    assert len(results) == 21
    best_result = min(results, key=lambda row: row["Best Cost"])
    print("\n=== Best Result Among Tested Settings ===")
    print("Total parameter settings:", len(results))
    print("Best setting:", best_result["Setting"])
    print("Best cost:", best_result["Best Cost"])
    print("Improvement:", best_result["Improvement (%)"], "%")
    print("Optimality gap:", best_result["Optimality Gap (%)"], "%")
    print("Runtime:", best_result["Runtime (s)"], "seconds")
    print("All solutions feasible:", all(row["Feasible"] for row in results))

    # 5. SAVE ONE COMPLETE CSV (A-U)
    output_path = BASE_FOLDER / "parameter_comparison_A_U.csv"
    save_csv(output_path, results)
    print("\nComplete A-U results saved to:", output_path)
    print("All experiments completed successfully.")


if __name__ == "__main__":
    run_comparison()

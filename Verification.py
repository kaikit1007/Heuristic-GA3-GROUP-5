"""
SQQPK3043 - Independent Verification of Simulated Annealing

This file uses the lecturer's 5x5 test matrix, not assign300.
It is independent of main.py so the test dataset is checked separately.
"""

import itertools
import math
import random


# 1. LECTURER'S 5x5 TEST DATASET
data = [
    [9, 2, 7, 8, 6],
    [6, 4, 3, 7, 5],
    [5, 8, 1, 8, 3],
    [7, 6, 9, 4, 2],
    [8, 5, 2, 9, 7],
]

INITIAL_TEMPERATURE = 10.0
COOLING_RATE = 0.995
MAX_ITERATIONS = 5000
RANDOM_SEED = 100
NT = 1

n = len(data)
print(f"Verification dataset loaded: {n} workers x {n} jobs")


# 2. OBJECTIVE FUNCTION
def total_cost(matrix, assignment):
    """Calculate the total cost of an assignment."""
    if len(assignment) != len(matrix):
        raise ValueError("Assignment length does not match the matrix.")
    return sum(matrix[worker][job] for worker, job in enumerate(assignment))


# 3. FEASIBILITY CHECK
def is_valid_assignment(matrix, assignment):
    n = len(matrix)
    return len(assignment) == n and sorted(assignment) == list(range(n))


# 4. LEAST COST METHOD
def least_cost_solution(matrix):
    """Select the lowest cost from the entire remaining cost matrix."""
    n = len(matrix)
    available_workers = set(range(n))
    available_jobs = set(range(n))
    assignment = [-1] * n

    while available_workers:
        lowest_cost = None
        selected_worker = None
        selected_job = None

        for worker in sorted(available_workers):
            for job in sorted(available_jobs):
                cost = matrix[worker][job]
                if lowest_cost is None or cost < lowest_cost:
                    lowest_cost = cost
                    selected_worker = worker
                    selected_job = job

        assignment[selected_worker] = selected_job
        available_workers.remove(selected_worker)
        available_jobs.remove(selected_job)

    return assignment


# 5. SWAP NEIGHBOURHOOD OPERATOR
def swap_neighbour(assignment, worker_a, worker_b):
    neighbour = assignment.copy()
    neighbour[worker_a], neighbour[worker_b] = (
        neighbour[worker_b], neighbour[worker_a]
    )
    return neighbour


# 6. SIMULATED ANNEALING
def simulated_annealing(
    matrix,
    initial,
    temperature=INITIAL_TEMPERATURE,
    cooling_rate=COOLING_RATE,
    iterations=MAX_ITERATIONS,
    seed=RANDOM_SEED,
    nt=NT,
    history=None
):
    """Same SA logic as main.py, independently implemented."""
    n = len(matrix)

    if not is_valid_assignment(matrix, initial):
        raise ValueError("Initial assignment is not feasible.")

    rng = random.Random(seed)
    current = initial.copy()
    current_cost = total_cost(matrix, current)
    best = current.copy()
    best_cost = current_cost
    total_moves = 0

    if history is not None:
        history.append((0, temperature, current_cost, best_cost))

    for _ in range(iterations):
        for _ in range(nt):
            worker_a, worker_b = rng.sample(range(n), 2)
            old_job_a = current[worker_a]
            old_job_b = current[worker_b]

            candidate = swap_neighbour(current, worker_a, worker_b)

            candidate_cost = (
                current_cost
                - matrix[worker_a][old_job_a]
                - matrix[worker_b][old_job_b]
                + matrix[worker_a][old_job_b]
                + matrix[worker_b][old_job_a]
            )

            difference = candidate_cost - current_cost

            if difference <= 0:
                accepted = True
            else:
                probability = (
                    math.exp(-difference / temperature)
                    if temperature > 0 else 0.0
                )
                accepted = rng.random() < probability

            if accepted:
                current = candidate
                current_cost = candidate_cost

                if current_cost < best_cost:
                    best = current.copy()
                    best_cost = current_cost

            total_moves += 1

        temperature *= cooling_rate

        if history is not None:
            history.append((total_moves, temperature, current_cost, best_cost))

    return best, best_cost


# 7. VERIFY THE OBJECTIVE FUNCTION
print("\n=== Verification 1: Objective Function ===")

known_optimal_assignment = [1, 0, 4, 3, 2]  # 1-based jobs: [2, 1, 5, 4, 3]
known_optimal_cost = total_cost(data, known_optimal_assignment)

print("Test assignment (1-based jobs):",
      [job + 1 for job in known_optimal_assignment])
print("Calculated objective value:", known_optimal_cost)

assert known_optimal_cost == 17
print("Objective function calculation: PASS")


# 8. VERIFY THE INITIAL SOLUTION
print("\n=== Verification 2: LCM Initial Solution ===")

initial = least_cost_solution(data)
initial_cost = total_cost(data, initial)

print("LCM assignment (1-based jobs):", [job + 1 for job in initial])
print("Initial total cost:", initial_cost)
print("Initial solution feasible:", is_valid_assignment(data, initial))

assert is_valid_assignment(data, initial)
assert initial_cost == 20
print("Initial solution feasibility: PASS")


# 9. VERIFY ASSIGNMENT CONSTRAINTS
print("\n=== Verification 3: Assignment Constraints ===")

assert len(initial) == n
assert len(set(initial)) == n
assert sorted(initial) == list(range(n))

print("Number of workers assigned:", len(initial))
print("Number of unique jobs:", len(set(initial)))
print("Every worker has exactly one job: PASS")
print("Every job is assigned exactly once: PASS")


# 10. VERIFY THE SWAP NEIGHBOURHOOD OPERATOR
print("\n=== Verification 4: Swap Neighbourhood Operator ===")

worker_a, worker_b = 0, 2
neighbour = swap_neighbour(initial, worker_a, worker_b)

incremental_cost = (
    initial_cost
    - data[worker_a][initial[worker_a]]
    - data[worker_b][initial[worker_b]]
    + data[worker_a][initial[worker_b]]
    + data[worker_b][initial[worker_a]]
)

recalculated_cost = total_cost(data, neighbour)

print("Original assignment:", [job + 1 for job in initial])
print("Neighbour assignment:", [job + 1 for job in neighbour])
print("Incremental cost:", incremental_cost)
print("Recalculated cost:", recalculated_cost)

assert is_valid_assignment(data, neighbour)
assert recalculated_cost == incremental_cost
assert sum(initial[i] != neighbour[i] for i in range(n)) == 2

print("Swap preserves assignment feasibility: PASS")
print("Incremental objective calculation: PASS")


# 11. VERIFY THE KNOWN OPTIMUM BY EXHAUSTIVE ENUMERATION
print("\n=== Verification 5: Known Optimal Solution ===")

optimal_assignment = min(
    itertools.permutations(range(n)),
    key=lambda assignment: total_cost(data, assignment)
)
optimal_cost = total_cost(data, optimal_assignment)

print("Exhaustive-search optimal assignment:",
      [job + 1 for job in optimal_assignment])
print("Known optimal objective value:", optimal_cost)

assert optimal_cost == 17
print("Known optimum verification: PASS")


# 12. VERIFY SIMULATED ANNEALING PERFORMANCE
print("\n=== Verification 6: Simulated Annealing ===")

history = []
best, best_cost = simulated_annealing(data, initial, history=history)

print("Initial cost:", initial_cost)
print("Best SA cost:", best_cost)
print("Known optimal cost:", optimal_cost)
print("Improvement:", initial_cost - best_cost)
print("Best assignment (1-based jobs):", [job + 1 for job in best])

assert is_valid_assignment(data, best)
assert total_cost(data, best) == best_cost
assert best_cost <= initial_cost
assert best_cost == optimal_cost

print("SA improves the initial solution: PASS")
print("SA reaches the known optimal solution: PASS")


# 13. FINAL VERIFICATION SUMMARY
print("\n==========================================")
print("FINAL VERIFICATION SUMMARY")
print("==========================================")
print("1. Objective function calculation: PASS")
print("2. Assignment constraints: PASS")
print("3. Initial LCM solution is feasible: PASS")
print("4. Swap neighbourhood operator: PASS")
print("5. Incremental cost calculation: PASS")
print("6. Known optimal solution identified: PASS")
print("7. Simulated Annealing reaches known optimum: PASS")
print("==========================================")

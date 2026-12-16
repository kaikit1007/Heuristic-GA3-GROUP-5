"""
SQQPK3043 - Simulated Annealing for the Assignment Problem
Main dataset: OR-Library assign300.txt

Place assign300.txt in the same folder as this file.
Dataset format expected:
    first integer = n
    next n*n integers = assignment cost matrix
"""

import math
import random
from pathlib import Path


# 1. DATASET AND BASELINE PARAMETERS
DATASET_FILENAME = "assign300.txt"

INITIAL_TEMPERATURE = 10.0
COOLING_RATE = 0.995
MAX_ITERATIONS = 500000
RANDOM_SEED = 100
NT = 1


def load_assignment_data(filename):
    """Load an n x n assignment cost matrix from a text file."""
    file_path = Path(__file__).with_name(filename)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cannot find {filename}. Put it in the same folder as main.py."
        )

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            numbers = [int(value) for value in file.read().split()]
    except ValueError as error:
        raise ValueError("The dataset must contain integer values only.") from error

    if not numbers:
        raise ValueError("The dataset file is empty.")

    n = numbers[0]
    values = numbers[1:]

    if n < 2:
        raise ValueError(f"Invalid matrix size: {n}. At least 2 workers are required.")

    if len(values) != n * n:
        raise ValueError(
            f"Invalid dataset size: expected {n*n} costs for a {n}x{n} matrix, "
            f"but found {len(values)}."
        )

    return [values[row*n:(row+1)*n] for row in range(n)]


data = load_assignment_data(DATASET_FILENAME)
print(f"Dataset loaded: {len(data)} workers x {len(data[0])} jobs")


# 2. OBJECTIVE FUNCTION
def total_cost(matrix, assignment):
    """Calculate the total cost of an assignment."""
    if len(assignment) != len(matrix):
        raise ValueError("Assignment length does not match the number of workers.")

    return sum(matrix[worker][job] for worker, job in enumerate(assignment))


# 3. FEASIBILITY CHECK
def is_valid_assignment(matrix, assignment):
    """Each worker receives one job and each job is used once."""
    n = len(matrix)
    return len(assignment) == n and sorted(assignment) == list(range(n))


# 4. INITIAL SOLUTION: LEAST COST METHOD
def least_cost_solution(matrix):
    """
    Select the lowest cost in the entire remaining matrix.
    Remove the selected worker row and job column, then repeat.
    Ties are resolved by the lowest worker index, then job index.
    """
    n = len(matrix)

    if any(len(row) != n for row in matrix):
        raise ValueError("The assignment cost matrix must be square.")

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


# 5. NEIGHBOURHOOD OPERATOR: SWAP
def swap_neighbour(assignment, worker_a, worker_b):
    """Return a new assignment after swapping two workers' jobs."""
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
    history=None,
    min_temperature=None,
    patience=None,
    trace=None,
    trace_limit=20
):
    """
    Simulated Annealing with swap neighbourhood and Metropolis acceptance.
    Nt is the number of neighbouring solutions tested at each temperature.
    """
    n = len(matrix)

    if n < 2:
        raise ValueError("Simulated Annealing requires at least 2 workers.")
    if not is_valid_assignment(matrix, initial):
        raise ValueError("The initial assignment is not feasible.")
    if temperature <= 0:
        raise ValueError("Initial temperature must be greater than zero.")
    if not 0 < cooling_rate < 1:
        raise ValueError("Cooling rate must be between 0 and 1.")
    if iterations <= 0 or nt <= 0:
        raise ValueError("Iterations and Nt must be positive integers.")

    rng = random.Random(seed)

    current = initial.copy()
    current_cost = total_cost(matrix, current)
    best = current.copy()
    best_cost = current_cost

    total_moves = 0
    last_improvement = 0

    if history is not None:
        history.append((0, temperature, current_cost, best_cost))

    stop_due_to_patience = False

    for _ in range(iterations):
        for _ in range(nt):
            worker_a, worker_b = rng.sample(range(n), 2)
            old_job_a = current[worker_a]
            old_job_b = current[worker_b]

            candidate = swap_neighbour(current, worker_a, worker_b)

            # Only two worker costs change after a swap, so calculate delta directly.
            candidate_cost = (
                current_cost
                - matrix[worker_a][old_job_a]
                - matrix[worker_b][old_job_b]
                + matrix[worker_a][old_job_b]
                + matrix[worker_b][old_job_a]
            )

            difference = candidate_cost - current_cost

            if difference <= 0:
                probability = 1.0
                random_number = None
                accepted = True
            else:
                probability = (
                    math.exp(-difference / temperature)
                    if temperature > 0 else 0.0
                )
                random_number = rng.random()
                accepted = random_number < probability

            if trace is not None and total_moves < trace_limit:
                trace.append((
                    total_moves + 1,
                    worker_a + 1,
                    worker_b + 1,
                    old_job_a + 1,
                    old_job_b + 1,
                    temperature,
                    current_cost,
                    candidate_cost,
                    difference,
                    probability,
                    random_number,
                    accepted
                ))

            if accepted:
                current = candidate
                current_cost = candidate_cost

                if current_cost < best_cost:
                    best = current.copy()
                    best_cost = current_cost
                    last_improvement = total_moves + 1

            total_moves += 1

            if (
                patience is not None
                and total_moves - last_improvement >= patience
            ):
                stop_due_to_patience = True
                break

        # Cool after completing the Nt neighbour trials.
        temperature *= cooling_rate

        if history is not None:
            history.append((total_moves, temperature, current_cost, best_cost))

        if stop_due_to_patience:
            break
        if min_temperature is not None and temperature <= min_temperature:
            break

    return best, best_cost


# 7. MAIN PROGRAM
if __name__ == "__main__":

    initial_assignment = least_cost_solution(data)
    initial_cost = total_cost(data, initial_assignment)

    print("\n=== LCM Initial Solution ===")
    for worker, job in enumerate(initial_assignment):
        print(
            f"Worker {worker + 1} -> Job {job + 1}; "
            f"cost = {data[worker][job]}"
        )

    initial_valid = is_valid_assignment(data, initial_assignment)
    print("Initial total cost:", initial_cost)
    print("Initial solution is feasible:", initial_valid)
    assert initial_valid

    print("\n=== Simulated Annealing Parameter Settings ===")
    print("Initial temperature:", INITIAL_TEMPERATURE)
    print("Cooling rate:", COOLING_RATE)
    print("Maximum iterations:", MAX_ITERATIONS)
    print("Random seed:", RANDOM_SEED)
    print("Nt:", NT)

    best_assignment, best_cost = simulated_annealing(data, initial_assignment)

    print("\n=== Simulated Annealing Best Solution ===")
    for worker, job in enumerate(best_assignment):
        print(
            f"Worker {worker + 1} -> Job {job + 1}; "
            f"cost = {data[worker][job]}"
        )

    improvement = initial_cost - best_cost
    improvement_percentage = (
        improvement / initial_cost * 100 if initial_cost != 0 else 0
    )
    final_valid = is_valid_assignment(data, best_assignment)

    print("Best total cost:", best_cost)
    print("Improvement:", improvement)
    print("Improvement percentage:", round(improvement_percentage, 2), "%")
    print("All workers have one unique job:", final_valid)

    assert final_valid
    assert total_cost(data, best_assignment) == best_cost

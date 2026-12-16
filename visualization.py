"""
SQQPK3043 - Simulated Annealing Visualizations

Uses assign300.txt loaded by main.py.
Generates 11 graphs and 3 CSV tables in the graphs folder.
"""

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt

from main import (
    data,
    least_cost_solution,
    total_cost,
    is_valid_assignment,
    simulated_annealing,
    RANDOM_SEED,
    NT,
)


# 1. COMMON INITIAL SOLUTION
initial = least_cost_solution(data)
initial_cost = total_cost(data, initial)

output_folder = Path(__file__).parent / "graphs"
output_folder.mkdir(exist_ok=True)

print("\n=== Visualization and Parameter Experiments ===")
print("Dataset:", len(data), "workers x", len(data), "jobs")
print("Initial solution: Least Cost Method")
print("Initial LCM cost:", initial_cost)
print("Random seed:", RANDOM_SEED)
print("Nt:", NT)


# 2. PARAMETER SETTINGS
# A is the baseline. Each other setting changes one factor at a time.
settings = [
    ("A", 10.0, 0.995, 5000, 1),
    ("B", 10.0, 0.995, 10000, 1),
    ("C", 10.0, 0.995, 50000, 1),
    ("D", 5.0, 0.995, 5000, 1),
    ("E", 20.0, 0.995, 5000, 1),
    ("F", 10.0, 0.990, 5000, 1),
    ("G", 10.0, 0.999, 5000, 1),
]


# 3. EXPERIMENT FUNCTION
def run_experiment(
    temperature,
    cooling_rate,
    iteration_limit,
    min_temperature=None,
    patience=None,
    trace=None
):
    """Run one SA experiment and return results and convergence history."""
    history = []
    start_time = time.perf_counter()

    assignment, best_cost = simulated_annealing(
        data,
        initial,
        temperature=temperature,
        cooling_rate=cooling_rate,
        iterations=iteration_limit,
        seed=RANDOM_SEED,
        nt=NT,
        history=history,
        min_temperature=min_temperature,
        patience=patience,
        trace=trace,
        trace_limit=20
    )

    runtime = time.perf_counter() - start_time

    assert is_valid_assignment(data, assignment)
    assert total_cost(data, assignment) == best_cost
    assert history[-1][3] == best_cost

    return assignment, best_cost, runtime, history


# 4. RUN THE SEVEN PARAMETER EXPERIMENTS
results = {}

print("\n=== Parameter Experiments ===")
print(
    f"{'Setting':<9}{'Temp':>8}{'Cooling':>10}"
    f"{'Iterations':>12}{'Best cost':>12}"
    f"{'Improve %':>12}{'Time (s)':>12}"
)

for name, temperature, cooling_rate, iterations, nt in settings:
    assignment, cost, runtime, history = run_experiment(
        temperature, cooling_rate, iterations
    )
    results[name] = (assignment, cost, runtime, history)

    improvement_percentage = (
        (initial_cost - cost) / initial_cost * 100
        if initial_cost != 0 else 0
    )

    print(
        f"{name:<9}{temperature:>8.2f}{cooling_rate:>10.3f}"
        f"{iterations:>12}{cost:>12}"
        f"{improvement_percentage:>11.2f}%{runtime:>12.4f}"
    )


# Save parameter comparison table.
parameter_csv = output_folder / "parameter_results.csv"

with open(parameter_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Setting", "Initial Temperature", "Cooling Rate",
        "Maximum Iterations", "Nt", "Random Seed",
        "Initial Cost", "Best Cost", "Improvement",
        "Improvement (%)", "Runtime (seconds)"
    ])

    for name, temperature, cooling_rate, iterations, nt in settings:
        assignment, cost, runtime, history = results[name]
        improvement = initial_cost - cost
        improvement_percentage = (
            improvement / initial_cost * 100
            if initial_cost != 0 else 0
        )

        writer.writerow([
            name, temperature, cooling_rate, iterations, nt,
            RANDOM_SEED, initial_cost, cost, improvement,
            round(improvement_percentage, 2), round(runtime, 6)
        ])


# 5. STOPPING-CRITERIA EXPERIMENTS
# The maximum-iteration experiment is setting C.
stops = {
    "Maximum 50,000": (
        results["C"][1], results["C"][2], results["C"][3]
    )
}

_, cost, runtime, history = run_experiment(
    10.0, 0.995, 50000, min_temperature=0.001
)
stops["Temperature <= 0.001"] = (cost, runtime, history)

_, cost, runtime, history = run_experiment(
    10.0, 0.995, 50000, patience=5000
)
stops["No improvement 5,000"] = (cost, runtime, history)

_, cost, runtime, history = run_experiment(
    10.0, 0.995, 50000, patience=10000
)
stops["No improvement 10,000"] = (cost, runtime, history)


print("\n=== Stopping Criteria (Maximum 50,000 Iterations) ===")

stopping_csv = output_folder / "stopping_results.csv"

with open(stopping_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Stopping Rule", "Actual Neighbourhood Moves",
        "Best Cost", "Improvement (%)", "Runtime (seconds)"
    ])

    for name, (cost, runtime, history) in stops.items():
        actual_iterations = history[-1][0]
        improvement_percentage = (
            (initial_cost - cost) / initial_cost * 100
            if initial_cost != 0 else 0
        )

        print(
            f"{name}: iterations={actual_iterations}, "
            f"cost={cost}, time={runtime:.4f}s"
        )

        writer.writerow([
            name, actual_iterations, cost,
            round(improvement_percentage, 2), round(runtime, 6)
        ])


# 6. GRAPH HELPER FUNCTIONS
def save_graph(filename):
    """Save the current graph as a high-resolution PNG."""
    plt.tight_layout()
    plt.savefig(output_folder / filename, dpi=300, bbox_inches="tight")
    print("Saved:", filename)


def bar_graph(labels, values, title, xlabel, ylabel, filename):
    """Create and save a labelled bar chart."""
    figure, axis = plt.subplots(figsize=(9, 5))
    bars = axis.bar(labels, values)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}" if isinstance(value, float) else str(value),
            ha="center",
            va="bottom"
        )

    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.tick_params(axis="x", rotation=10)

    maximum = max(values) if values else 1
    axis.set_ylim(0, maximum * 1.18 if maximum > 0 else 1)

    save_graph(filename)


def convergence_graph(keys, labels, title, filename):
    """Plot best-so-far objective values against iteration."""
    figure, axis = plt.subplots(figsize=(9, 5))

    for key, label in zip(keys, labels):
        history = results[key][3]
        axis.step(
            [row[0] for row in history],
            [row[3] for row in history],
            where="post",
            label=label
        )

    axis.set_title(title)
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Best total assignment cost")
    axis.grid(alpha=0.25)
    axis.legend()
    save_graph(filename)


# 7. CONVERGENCE GRAPHS
print("\n=== Generating 11 Graphs ===")
print("Output folder:", output_folder.resolve())

convergence_graph(
    ["D", "A", "E"],
    ["T = 5", "T = 10", "T = 20"],
    "Convergence by Initial Temperature (Cooling Rate = 0.995, N = 5,000)",
    "01a_temperature_convergence.png"
)

convergence_graph(
    ["F", "A", "G"],
    ["Cooling rate = 0.990", "Cooling rate = 0.995", "Cooling rate = 0.999"],
    "Convergence by Cooling Rate (T = 10, N = 5,000)",
    "01b_cooling_convergence.png"
)

convergence_graph(
    ["A", "B", "C"],
    ["N = 5,000", "N = 10,000", "N = 50,000"],
    "Convergence by Maximum Iterations (T = 10, Cooling Rate = 0.995)",
    "01c_iteration_convergence.png"
)


# 8. PARAMETER COMPARISON BAR CHARTS
bar_graph(
    ["5", "10", "20"],
    [results[key][1] for key in ["D", "A", "E"]],
    "Effect of Initial Temperature (Cooling Rate = 0.995, N = 5,000)",
    "Initial Temperature", "Best Total Cost",
    "02_initial_temperature.png"
)

bar_graph(
    ["0.990", "0.995", "0.999"],
    [results[key][1] for key in ["F", "A", "G"]],
    "Effect of Cooling Rate (T = 10, N = 5,000)",
    "Cooling Rate", "Best Total Cost",
    "03_cooling_rate.png"
)

bar_graph(
    ["5,000", "10,000", "50,000"],
    [results[key][1] for key in ["A", "B", "C"]],
    "Effect of Maximum Iterations (T = 10, Cooling Rate = 0.995)",
    "Maximum Iterations", "Best Total Cost",
    "04_iteration_limit.png"
)


# 9. TEMPERATURE SCHEDULE GRAPH
figure, axis = plt.subplots(figsize=(9, 5))

for name, cooling_rate in [("F", 0.990), ("A", 0.995), ("G", 0.999)]:
    history = results[name][3]
    axis.semilogy(
        [row[0] for row in history],
        [row[1] for row in history],
        label=f"Cooling rate = {cooling_rate:.3f}"
    )

axis.set_title("Geometric Temperature Schedules (Initial Temperature = 10)")
axis.set_xlabel("Iteration")
axis.set_ylabel("Temperature (log scale)")
axis.grid(alpha=0.25)
axis.legend()
save_graph("05_temperature_schedule.png")


# 10. STOPPING-CRITERIA GRAPHS
stop_labels = list(stops.keys())
stop_costs = [result[0] for result in stops.values()]
stop_iterations = [result[2][-1][0] for result in stops.values()]

bar_graph(
    stop_labels,
    stop_costs,
    "Stopping Criteria: Final Solution Quality",
    "Stopping Rule", "Best Total Cost",
    "06_stopping_cost.png"
)

bar_graph(
    stop_labels,
    stop_iterations,
    "Stopping Criteria: Computational Effort",
    "Stopping Rule", "Actual Neighbourhood Moves",
    "07_stopping_iterations.png"
)


# 11. RUNTIME GRAPH
bar_graph(
    list(results.keys()),
    [result[2] for result in results.values()],
    "SA Runtime by Parameter Setting",
    "Parameter Setting", "Runtime (seconds)",
    "08_runtime.png"
)


# 12. RANDOM-NUMBER ACCEPTANCE DEMONSTRATION
trace = []

trace_assignment, trace_cost, _, trace_history = run_experiment(
    10.0, 0.995, 5000, trace=trace
)

assert trace_cost == results["A"][1]

trace_csv = output_folder / "random_number_trace.csv"

with open(trace_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Iteration", "Worker A", "Worker B",
        "Job A Before Swap", "Job B Before Swap",
        "Temperature", "Current Cost", "Candidate Cost",
        "Cost Difference", "Acceptance Probability",
        "Random Number", "Decision"
    ])

    for record in trace:
        writer.writerow([
            *record[:-1],
            "Accept" if record[-1] else "Reject"
        ])


print("\n=== Actual Random-Number Demonstration (First 20 Moves) ===")
print(
    f"{'Step':>5} {'Swap':>10} {'T':>9} {'Old':>8} "
    f"{'New':>8} {'Delta':>8} {'P':>12} {'r':>10} {'Decision':>10}"
)

for (
    step, worker_a, worker_b, job_a, job_b, temperature,
    old_cost, new_cost, difference, probability, random_number, accepted
) in trace:

    random_text = "--" if random_number is None else f"{random_number:.6f}"

    print(
        f"{step:>5} {f'{worker_a}/{worker_b}':>10} "
        f"{temperature:>9.4f} {old_cost:>8} {new_cost:>8} "
        f"{difference:>8} {probability:>12.6g} {random_text:>10} "
        f"{'Accept' if accepted else 'Reject':>10}"
    )

print("-- means no random acceptance draw was needed because candidate cost was not worse.")
print("For a worse move: P = exp(-Delta / T); accept only when r < P.")


# Graph 11: random number versus acceptance probability.
worse_moves = [record for record in trace if record[10] is not None]
figure, axis = plt.subplots(figsize=(10, 5))

if worse_moves:
    steps = [record[0] for record in worse_moves]
    probabilities = [record[9] for record in worse_moves]

    accepted_moves = [record for record in worse_moves if record[11]]
    rejected_moves = [record for record in worse_moves if not record[11]]

    axis.plot(
        steps, probabilities, marker="o",
        label="Acceptance probability (P)"
    )

    if accepted_moves:
        axis.scatter(
            [record[0] for record in accepted_moves],
            [record[10] for record in accepted_moves],
            marker="o", label="Random number: accepted", zorder=3
        )

    if rejected_moves:
        axis.scatter(
            [record[0] for record in rejected_moves],
            [record[10] for record in rejected_moves],
            marker="x", label="Random number: rejected", zorder=3
        )

    axis.set_xticks(steps)
    axis.set_ylim(0, 1.05)
    axis.legend()
else:
    axis.text(
        0.5, 0.5,
        "No worsening moves occurred in the first 20 iterations.",
        ha="center", va="center", transform=axis.transAxes
    )

axis.set_title("Random Numbers and Acceptance Probability (First 20 Moves)")
axis.set_xlabel("Iteration (worsening candidates only)")
axis.set_ylabel("Probability / Random Number")
axis.grid(alpha=0.25)
save_graph("09_random_acceptance.png")


# 13. FINISH
print("\nSaved 11 graphs and 3 CSV tables in:")
print(output_folder.resolve())

plt.show()

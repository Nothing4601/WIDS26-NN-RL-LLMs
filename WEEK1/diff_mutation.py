"""
Extreme Mutation Rate Experiment: 0%, 1%, and 50% vs. Character Length
Uses unmodified ga_original.py with 1 fixed seed and parallel execution.
"""

import os
import time
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import matplotlib.pyplot as plt

import week1_complete as ga  # Unmodified GA logic

# ==========================================
# 1. SETTINGS
# ==========================================
SEED = 42
POP_SIZE = 100
MAX_GENS = 5000  # Matches your main report (change to 500 for a quick ~15s preview)

MUTATION_RATES = {
    "0% Mutation (0.00)": 0.0,
    "1% Mutation (0.01)": 0.01,
    "50% Mutation (0.50)": 0.50,
}

OUTPUT_DIR = "experiment_outputs"
DATASET_CSV = os.path.join(OUTPUT_DIR, "test_datasets.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. UNMODIFIED GA RUNNER (SINGLE SEED)
# ==========================================
def run_ga_once(target_text, pop_size, mutation_rate, max_generations, seed):
    random.seed(seed)

    ga.TARGET = target_text
    ga.N = len(target_text)
    ga.POP_SIZE = pop_size
    ga.MUTATION_RATE = mutation_rate
    ga.MAX_GENERATIONS = max_generations

    start = time.perf_counter()

    population = [ga.random_string() for _ in range(ga.POP_SIZE)]
    generation = 1
    best_score = 0
    converged = False

    while generation <= ga.MAX_GENERATIONS:
        best_string = max(population, key=ga.fitness)
        score = ga.fitness(best_string)
        best_score = score

        if score == ga.N:
            converged = True
            break

        new_pop = [best_string]
        while len(new_pop) < ga.POP_SIZE:
            p1 = ga.pick_parent(population)
            p2 = ga.pick_parent(population)
            child = ga.crossover(p1, p2)
            child = ga.mutate(child, rate=mutation_rate)
            new_pop.append(child)

        population = new_pop
        generation += 1

    elapsed = time.perf_counter() - start
    return {
        "final_fitness": best_score,
        "fitness_pct": (best_score / ga.N) * 100.0,
        "generations_used": generation if converged else ga.MAX_GENERATIONS,
        "converged": int(converged),
        "exec_time_sec": elapsed,
    }


def _worker(task):
    row, mut_label, mut_val = task
    res = run_ga_once(row["text"], POP_SIZE, mut_val, MAX_GENS, SEED)
    return {
        "test_case_id": row["test_case_id"],
        "category": row["category"],
        "word_count": row["word_count"],
        "char_count": row["char_count"],
        "mutation_label": mut_label,
        "mutation_rate": mut_val,
        "seed": SEED,
        **res,
    }


# ==========================================
# 3. RUN & PLOT
# ==========================================
def main():
    ds_df = pd.read_csv(DATASET_CSV).sort_values("char_count")

    tasks = []
    for _, row in ds_df.iterrows():
        row_dict = row.to_dict()
        for mut_label, mut_val in MUTATION_RATES.items():
            tasks.append((row_dict, mut_label, mut_val))

    print(f"Running {len(tasks)} runs (16 lengths x 3 mutation rates, Seed={SEED})...")
    results = []
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(_worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures), start=1):
            results.append(fut.result())
            if i % 8 == 0 or i == len(tasks):
                print(f"Progress: {i}/{len(tasks)} completed...")

    res_df = pd.DataFrame(results).sort_values(["mutation_rate", "char_count"])
    csv_path = os.path.join(OUTPUT_DIR, "extreme_mutation_results.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")

    # Plot: Character Length vs. Final Best Fitness (%)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
    })

    styles = {
        "0% Mutation (0.00)":  ("#0D9488", "o", "-"),   # Teal Circle
        "1% Mutation (0.01)":  ("#1D4ED8", "s", "-"),   # Blue Square
        "50% Mutation (0.50)": ("#DC2626", "^", "--"),  # Red Triangle
    }

    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for label, (color, marker, ls) in styles.items():
        sub = res_df[res_df["mutation_label"] == label].sort_values("char_count")
        ax.plot(
            sub["char_count"],
            sub["fitness_pct"],
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=6.5,
        )

    # Random-chance baseline (1 / 53 characters = 1.89%)
    ax.axhline(100 / len(ga.CHARS), color="#64748B", linestyle=":", linewidth=1.4,
               label=f"Random Chance Baseline ({100/len(ga.CHARS):.2f}%)")

    ax.set_xlabel("Sentence Length (Characters)")
    ax.set_ylabel("Final Best Fitness (%)")
    ax.set_ylim(0, 106)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        title="Mutation Rate (Circle = 0% | Square = 1% | Triangle = 50%)",
        title_fontsize=9,
    )
    fig.suptitle(
        f"Effect of Extreme Mutation Rates (0%, 1%, 50%) vs. Character Length (Pop={POP_SIZE}, Seed={SEED})",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])

    img_path = os.path.join(OUTPUT_DIR, "graph_extreme_mutations.png")
    plt.savefig(img_path, dpi=240)
    plt.close()
    print(f"Saved graph to {img_path}")


if __name__ == "__main__":
    main()